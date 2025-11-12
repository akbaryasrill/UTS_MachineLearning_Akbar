
using System;
using System.Collections.Generic;
using System.Linq;
using System.IO;
using System.Text.RegularExpressions; 
using Microsoft.ML;
using Microsoft.ML.Data;


const string NAMA_FILE_CSV = "Liputan6_Scraping_makan bergizi gratis.csv"; //ganti nama file csv baru jika ingin ganti topik berita 
const int INDEX_KOLOM_TEKS = 0;              //untuk mengganti indeks kolom yg ingin di ambil bagiannya pada teks(0, 1, 2, dst)

var mlContext = new MLContext(seed: 0);
Console.WriteLine($"\n== Mulai Pelatihan Model Deteksi Hoax (ML.NET) ==\n");

string CleanText(string text)
{
    if (string.IsNullOrEmpty(text)) return string.Empty;
    
    text = Regex.Replace(text, @"http\S+|www\S+", "");
    text = Regex.Replace(text, @"@\w+", "");
    text = Regex.Replace(text, @"#\w+", "");
    return text.Trim('"').Trim(); 
}

Console.WriteLine($"1. Memuat dan Menandai Data dari {NAMA_FILE_CSV}");

var rawData = File.ReadLines(NAMA_FILE_CSV).Skip(1)
    .Select(line => line.Split(','))
    .Where(parts => parts.Length > INDEX_KOLOM_TEKS) 
    .Select(parts => new BeritaInput { Content = parts[INDEX_KOLOM_TEKS] })
    .ToList();

var labeledData = rawData.Select(d =>
{
    d.Content = CleanText(d.Content); 
    var content = d.Content?.ToLowerInvariant() ?? "";
    
    string[] hoaxKeywords = new[] {
        "klaim palsu", "bahaya besar", "larangan total", "konspirasi",
        "gawat darurat", "wabah", "terbukti salah","segera sebarkan", "tersembunyi",
        "mutlak", "pasti benar","cepat", "segera", "viral", "sebarkan", "jangan buka",
        "waspada", "peringatan","satu-satunya", "pasti", "terbukti"
    };
    
    string[] faktaKeywords = new[] {
        "konfirmasi", "penjelasan resmi", "otoritas", "dari bpom", "verifikasi",
        "klarifikasi", "temuan data", "bukti penelitian", "kementerian", 
        "dinyatakan", "berdasarkan data", "himbauan", "aturan","kemendag", "kemenkes", "kementerian", "polri", "badan",
        "otoritas", "resmi", "regulasi", "undang-undang", "pemerintah","data", "investigasi"
    };
    
    if (string.IsNullOrEmpty(content))
    {
        d.Label = "Netral"; 
    }else if (hoaxKeywords.Any(k => content.Contains(k)))
    {
        d.Label = "Hoax";
    }else if (faktaKeywords.Any(k => content.Contains(k)))
    {
        d.Label = "Fakta";
    }else
    {
        d.Label = "Netral";
    }
    
    return d;
}).Where(d => !string.IsNullOrEmpty(d.Content)).ToList();

var dataView = mlContext.Data.LoadFromEnumerable(labeledData);

var splitData = mlContext.Data.TrainTestSplit(dataView, testFraction: 0.3, seed: 1);
var trainingData = splitData.TrainSet;
var testingData = splitData.TestSet;

Console.WriteLine($"\n2. Melatih Model (SDCA Maximum Entropy) menggunakan {trainingData.GetRowCount()} data.");

var trainingPipeline = mlContext.Transforms.Conversion.MapValueToKey(
        outputColumnName: "LabelKey",
        inputColumnName: nameof(BeritaInput.Label))
    .Append(mlContext.Transforms.Text.FeaturizeText(
        outputColumnName: "Features",
        inputColumnName: nameof(BeritaInput.Content))) 
    .Append(mlContext.MulticlassClassification.Trainers.SdcaMaximumEntropy(
        labelColumnName: "LabelKey",
        featureColumnName: "Features"))
    .Append(mlContext.Transforms.Conversion.MapKeyToValue(
        outputColumnName: nameof(BeritaPrediction.PredictedLabel),
        inputColumnName: "PredictedLabel"));

var trainedModel = trainingPipeline.Fit(trainingData);

Console.WriteLine("3. Evaluasi Model");

var predictions = trainedModel.Transform(testingData);
var metrics = mlContext.MulticlassClassification.Evaluate(predictions, "LabelKey");

const double TARGET_AKURASI = 0.80; 

Console.WriteLine($"\n--- Hasil Evaluasi Model (Menggunakan {testingData.GetRowCount()} data) ---");
Console.WriteLine($"Akurasi Model (Micro-Accuracy): {metrics.MicroAccuracy:P2}");
Console.WriteLine($"Akurasi Model (Macro-Accuracy): {metrics.MacroAccuracy:P2}");
Console.WriteLine($"Log Loss: {metrics.LogLoss:F4}");
Console.WriteLine("----------------------------------------------------------------\n");

if (metrics.MicroAccuracy < TARGET_AKURASI)
{
    Console.ForegroundColor = ConsoleColor.Red;
    Console.WriteLine($"❌ KEGAGALAN VALIDASI MODEL: Akurasi ({metrics.MicroAccuracy:P2}) TIDAK mencapai target minimum {TARGET_AKURASI:P0}.");
    Console.WriteLine("Tindakan yang Perlu Diambil:");
    Console.WriteLine("1. Periksa dan Perluas Logika Pelabelan Sintetis.");
    Console.WriteLine("2. Coba latih ulang dengan data yang lebih banyak atau algoritma yang berbeda.");
    Console.ResetColor();
    
}
else
{
    Console.ForegroundColor = ConsoleColor.Green;
    Console.WriteLine($"✅ MODEL BERHASIL: Akurasi ({metrics.MicroAccuracy:P2}) telah mencapai target minimum {TARGET_AKURASI:P0}.");
    Console.ResetColor();
}

Console.WriteLine("4. Contoh Prediksi Data Baru (Diambil Otomatis dari Dataset)");

var predictor = mlContext.Model.CreatePredictionEngine<BeritaInput, BeritaPrediction>(trainedModel);

var random = new Random();
var examples = labeledData.OrderBy(x => random.Next()).Take(3).ToList();

Console.WriteLine($"\n--- 3 Contoh Prediksi Acak (Topik: {NAMA_FILE_CSV}) ---");

foreach (var example in examples)
{
    var inputData = new BeritaInput { Content = CleanText(example.Content) };
    var result = predictor.Predict(inputData);
    Console.WriteLine($"\n[Prediksi Model: {result.PredictedLabel}] (Label Sintetis: {example.Label})");
    string snippet = inputData.Content.Length > 80 ? inputData.Content.Substring(0, 80) + "..." : inputData.Content;
    Console.WriteLine($"Teks: {snippet}");
}

public class BeritaInput
{
    public string Content { get; set; } = null!; 
    public string Label { get; set; } = null!;
}

public class BeritaPrediction
{
    [ColumnName("PredictedLabel")]
    public string PredictedLabel { get; set; } = null!;
    public float[] Score { get; set; } = null!; 
}
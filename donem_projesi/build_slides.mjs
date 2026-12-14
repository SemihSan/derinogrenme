import fs from "node:fs/promises";
import path from "node:path";
import { execFileSync } from "node:child_process";
import { fileURLToPath, pathToFileURL } from "node:url";

const root = path.dirname(fileURLToPath(import.meta.url));
const modules = process.env.RUNTIME_NODE_MODULES;
const skill = process.env.PRESENTATIONS_SKILL;
const python = process.env.RUNTIME_PYTHON;
if (!modules || !skill || !python) throw new Error("Set RUNTIME_NODE_MODULES, PRESENTATIONS_SKILL, RUNTIME_PYTHON.");
const { Presentation, PresentationFile } = await import(pathToFileURL(path.join(modules, "@oai/artifact-tool/dist/artifact_tool.mjs")).href);
const helpers = await import(pathToFileURL(path.join(skill, "container_tools/artifact_tool_utils.mjs")).href);
const results = JSON.parse(await fs.readFile(path.join(root, "results/metrics.json"), "utf8"));
const analysis = JSON.parse(await fs.readFile(path.join(root, "results/analysis.json"), "utf8"));
const deck = Presentation.create({ slideSize: { width: 1280, height: 720 } });
const FONT = "Arial";
const c = { paper: "#F8FAFC", ink: "#102434", muted: "#476072", teal: "#08766B", light: "#E1F3EF",
  dark: "#0D2636", white: "#FFFFFF", quiet: "#BBD5DB", rule: "#D4E0E6", warm: "#A33B29" };
const src = {
  data: "Bitext Customer Support Dataset · https://huggingface.co/datasets/bitext/Bitext-customer-support-llm-chatbot-training-dataset",
  cho: "Cho ve ark., EMNLP 2014 · https://arxiv.org/abs/1406.1078",
  wang: "Wang ve Manning, ACL 2012 · https://aclanthology.org/P12-2018/",
  larson: "Larson ve ark., EMNLP-IJCNLP 2019 · https://arxiv.org/abs/1909.02027",
  metric: "Proje ölçümleri · results/metrics.json, results/analysis.json ve results/selection.json",
};
const noLine = { style: "solid", fill: "none", width: 0 };
const pct = v => `%${(v * 100).toFixed(2).replace(".", ",")}`;
const dec = (v, n = 4) => v.toFixed(n).replace(".", ",");
// Use an exactly representable grid so the chart cache and workbook agree byte for byte on numbers.
const chartLoss = value => Math.round(Math.log10(value) * 4096) / 4096;

function box(slide, x, y, width, height, fill) {
  return slide.shapes.add({ geometry: "rect", position: { left: x, top: y, width, height }, fill, line: noLine });
}
function write(slide, name, value, x, y, width, height, opts = {}) {
  const shape = slide.shapes.add({ name, geometry: "textbox", position: { left: x, top: y, width, height }, fill: "none", line: noLine });
  shape.text = value;
  shape.text.style = { fontFamily: FONT, fontSize: `${opts.pt ?? 19}pt`, bold: opts.bold ?? false,
    color: opts.color ?? c.ink, verticalAlignment: "top", alignment: opts.align ?? "left",
    insets: { left: 0, right: 0, top: 0, bottom: 0 } };
  return shape;
}
function notes(slide, cues, sources = []) {
  slide.speakerNotes.text = helpers.makeSpeakerNotesParagraphs({ cues, sources });
}
function page(section, title, hint, source) {
  const slide = deck.slides.add();
  slide.background.fill = c.paper;
  box(slide, 0, 0, 16, 720, c.teal);
  write(slide, "Section", section, 68, 42, 1120, 25, { pt: 12, bold: true, color: c.teal });
  write(slide, "Title", title, 68, 77, 1144, 61, { pt: 32, bold: true });
  write(slide, "Subtitle", hint.replace(/\.$/, ""), 68, 148, 1144, 55, { pt: 17, color: c.muted });
  if (source) write(slide, "Source", source, 68, 665, 1065, 23, { pt: 10.5, color: c.muted });
  write(slide, "Slide count", `${deck.slides.items.length} / 10`, 1137, 662, 75, 23, { pt: 11, align: "right", color: c.muted });
  return slide;
}
function block(slide, heading, body, x, y, width, bodyHeight = 86) {
  write(slide, "Panel heading", heading, x, y, width, 36, { pt: 21, bold: true });
  write(slide, "Explanation", body, x, y + 42, width, bodyHeight, { pt: 17, color: c.muted });
}
function table(slide, headers, rows, widths, top) {
  const x = 68;
  const total = widths.reduce((a, b) => a + b);
  const rowH = 53;
  box(slide, x, top, total, rowH, c.dark);
  for (const [r, row] of [headers, ...rows].entries()) {
    if (r && r % 2 === 0) box(slide, x, top + rowH * r, total, rowH, c.light);
    let left = x;
    row.forEach((text, col) => {
      write(slide, r ? `Row ${r} cell ${col + 1}` : `Column ${col + 1}`, text, left + 14,
        top + r * rowH + 12, widths[col] - 28, 29,
        { pt: 16, color: r ? c.ink : c.white, bold: !r || col === 0, align: col ? "center" : "left" });
      left += widths[col];
    });
  }
}

{
  const s = deck.slides.add();
  s.background.fill = c.dark;
  box(s, 68, 72, 78, 6, "#5BD6B6");
  write(s, "Department", "DERİN ÖĞRENME · DÖNEM PROJESİ", 68, 104, 1050, 30, { pt: 15, bold: true, color: c.quiet });
  write(s, "Title", "BizPilot Niyet\nYönlendirici", 68, 170, 1130, 180, { pt: 58, color: c.white, bold: true });
  write(s, "Subtitle", "İngilizce müşteri mesajlarından bilgi kategorisine", 72, 370, 1080, 50, { pt: 25, color: c.quiet });
  write(s, "Presenter", "Semihcan Kadıoğlu · 24120205084", 72, 508, 1060, 40, { pt: 24, bold: true, color: c.white });
  write(s, "Role", "Bireysel proje · Veri hazırlama, eğitim, değerlendirme ve demo", 72, 565, 1120, 45, { pt: 17, color: c.quiet });
  notes(s, ["BizPilot'ın bilgi aramasından önce niyet belirleme problemini anlat. İade takibi ve sipariş takibi benzer ifadeler içerebilir.", "Proje bireyseldir. Arayüz RAG bileşenine verilecek kategori filtresini üretir."]);
}
{
  const s = page("PROBLEM VE VERİ", "Bir mesaj, 27 niyet ve bir bilgi kategorisi", "Bitext’in İngilizce müşteri desteği örnekleri modelin öğrenme ve test verisini sağladı.", "Kaynak · Bitext Customer Support Dataset, CSV sürümü 430d1a8");
  table(s, ["Bölüm", "Örnek", "Kullanım"], [["Eğitim", "13.244", "Sözlük ve ağırlık"], ["Doğrulama", "2.838", "Epoch ve skor eşiği"], ["Ana test", "2.838", "Niyet doğruluğu"], ["Yazım hatası testi", "4.701", "Ayrı Z etiketli örnekler"]], [338, 238, 568], 220);
  write(s, "Data preparation", "26.872 ham satır · 3.251 normalize tekrar birleştirildi · 11 bilgi kategorisi", 68, 519, 1144, 39, { pt: 17, bold: true });
  write(s, "Normalization", "Küçük harf, kelime tokenizasyonu, sayı ve alan maskeleme. Train dışında sözlük uyumu yok.", 68, 573, 1144, 43, { pt: 16, color: c.muted });
  notes(s, ["Ham CSV'de niyet başına 950–1.000 satır var. Ana test sınıf desteği 41–120.", "Normalize metnin hiçbir kopyası bölümler arasında geçmiyor. Yakın şablonlar geçebilir."], [src.data, src.metric]);
}
{
  const s = page("LİTERATÜR", "Klasik taban çizgisi kısa mesajlarda güçlü", "Wang ve Manning, farklı metin sınıflandırma görevlerinde unigram ve bigramları karşılaştırdı.", "Kaynak · Wang ve Manning, Baselines and Bigrams, ACL 2012");
  block(s, "Neden TF-IDF + lojistik regresyon?", "Kelime ve kelime çiftleri, az hesap maliyetiyle niyete ait sözcük sinyallerini yakalar.", 68, 225, 530);
  block(s, "Nerede zorlanabilir?", "Uzun bağlamı doğrudan temsil etmez. Yeni yazımlar ve dolaylı ifadeler n-gramların dışında kalabilir.", 662, 225, 550);
  box(s, 68, 455, 1144, 105, c.light);
  write(s, "Fair comparison", "Bu projede iki model aynı mesajlar ve aynı veri ayrımlarıyla karşılaştırıldı.", 95, 478, 1086, 61, { pt: 21, bold: true });
  notes(s, ["Makale duygu ve konu sınıflandırması üzerine. Bizim taban çizgimiz aynı fikri niyet sınıflandırmasına uygular.", "Lojistik regresyon ve BiGRU'nun Bitext skorları bu deneyden geliyor."], [src.wang, src.metric]);
}
{
  const s = page("LİTERATÜR", "GRU bağlamı öğrenir, kapsam testi ayrı kalır", "Kapılı tekrar yapısı, kısa bir mesajda hangi bilginin taşınacağını öğrenebilir.", "Kaynak · Cho ve ark., 2014 · Larson ve ark., 2019");
  block(s, "Cho ve arkadaşları · GRU", "RNN Encoder–Decoder’da kapılar, geçmiş bilginin ne kadar korunacağını öğrenir. Biz iki yönü de sınıflandırmada kullanıyoruz.", 68, 225, 540, 165);
  block(s, "Larson ve arkadaşları · kapsam dışı", "Desteklenen niyetler ile kapsam dışı istekleri ayırmayı ayrı bir değerlendirme olarak ele alır.", 661, 225, 551, 165);
  box(s, 68, 465, 1144, 96, c.light);
  write(s, "Takeaway", "Sınıf içi skor eşiği, kapsam dışı mesajlar üzerinde ayrıca sınanmalı.", 95, 488, 1086, 55, { pt: 20, bold: true });
  notes(s, ["Cho'nun görevi makine çevirisiydi. Buradaki model bir encoder ve sınıflandırma başlığı içerir.", "Larson, yüksek in-scope başarısının OOD performansına eş olmadığını veri üzerinde gösterir."], [src.cho, src.larson]);
}
{
  const s = page("KENDİ ÇÖZÜMÜMÜZ", "İki yönlü GRU mesajı 27 skora dönüştürüyor", "Ağırlıklar sıfırdan öğrenildi. Vocabulary ve TF-IDF yalnızca eğitim verisine uyduruldu.", "Kaynak · router.py ve kaydedilmiş model yapılandırması");
  const stages = [["TOKEN", "40 uzunluk"], ["EMBEDDING", "96 boyut"], ["İKİ YÖNLÜ GRU", "96 × 2"], ["MASKELİ MAX", "192 özellik"], ["LINEAR", "27 logit"]];
  stages.forEach(([label, value], i) => {
    const x = 68 + i * 232;
    box(s, x, 245, 216, 110, i === 2 ? c.dark : c.light);
    write(s, `Layer ${i + 1}`, label, x + 12, 264, 192, 30, { pt: 13, bold: true, color: i === 2 ? c.white : c.teal });
    write(s, `Layer value ${i + 1}`, value, x + 12, 305, 192, 32, { pt: 16, color: i === 2 ? c.white : c.ink });
  });
  block(s, "163.131 parametre", "Padding konumları havuzlama dışında tutulur. Havuzlama sonrası dropout 0,25 uygulanır.", 68, 417, 530, 114);
  block(s, "Niyet ve bilgi kategorisi", "Softmax ilk üç skoru verir. Seçilen niyet, örneğin track_refund, REFUND bölümüne eşlenir.", 665, 417, 546, 114);
  notes(s, ["Embedding 96. Her yönde gizli boyut 96 olduğu için iki yönün çıktısı 192.", "CrossEntropyLoss doğrudan logits alır. Sağ padding tüm örneklerde aynı uzunlukta, padding konumları max pooling'de maskeli."], [src.cho, src.metric]);
}
{
  const s = page("KENDİ ÇÖZÜMÜMÜZ", "Model 12 epoch boyunca eğitildi", "AdamW, LR 0,003, batch 128, cross-entropy ve gradient clip 1,0.", "Kaynak · results/metrics.json ve results/selection.json");
  const data = results.history;
  const chart = s.charts.add("line", { position: { left: 68, top: 221, width: 710, height: 386 },
    categories: data.map(r => String(r.epoch)),
    series: [{ name: "Eğitim", values: data.map(r => chartLoss(r.train_loss)), fill: c.ink, line: { style: "solid", fill: c.ink, width: 3 } },
      { name: "Doğrulama", values: data.map(r => chartLoss(r.val_loss)), fill: c.teal, line: { style: "solid", fill: c.teal, width: 3 } }],
    title: "Log10 cross-entropy", hasLegend: true, legend: { position: "bottom" },
    xAxis: { textStyle: { fontSize: "12pt" }, position: "bottom" },
    yAxis: { textStyle: { fontSize: "12pt" }, min: -4, max: 0, majorUnit: 1 } });
  helpers.applyPresentationChartFont(chart, { fontFamily: FONT });
  block(s, "Epoch 12 seçildi", `En düşük doğrulama kaybı ${dec(data[results.best_epoch - 1].val_loss)}. Eşik doğrulamada %30.`, 814, 253, 395, 104);
  block(s, "RTX 3070 Laptop GPU", `${dec(results.training_seconds, 1)} saniye. Test sonuçları model ve eşik sabitlendikten sonra ölçüldü.`, 814, 423, 395, 117);
  notes(s, ["Eğitim kaybı batch ortalamalarının örnek sayısı ağırlıklı toplamı. Doğrulama kaybı epoch sonunda eval modunda.", "Eşik, validation accuracy hedefi %95 ve en az %10 kapsama koşuluyla grid üzerinden seçildi."], [src.metric]);
}
{
  const s = page("SONUÇLAR", "Yazım hatası testinde TF-IDF önde", "Ana testte modeller birbirine yakın. Yazım hatası grubunda sıralama tersine dönüyor.", "Kaynak · results/metrics.json · Macro F1 her sınıfa eşit ağırlık verir");
  const r = results;
  table(s, ["Test ve model", "Örnek", "Accuracy", "Macro F1"],
    [["Ana · TF-IDF + LR", "2.838", pct(r.test.baseline.accuracy), dec(r.test.baseline.macro_f1)],
     ["Ana · BiGRU", "2.838", pct(r.test.gru.accuracy), dec(r.test.gru.macro_f1)],
     ["Yazım hatası · TF-IDF + LR", "4.701", pct(r.typo_stress.baseline.accuracy), dec(r.typo_stress.baseline.macro_f1)],
     ["Yazım hatası · BiGRU", "4.701", pct(r.typo_stress.gru.accuracy), dec(r.typo_stress.gru.macro_f1)]], [425, 180, 280, 259], 220);
  write(s, "Interpretation", "Benzer üretim şablonları, ana test başarısını yükseltebilir. Gerçek destek mesajları ayrı ölçülmeli.", 68, 528, 1120, 55, { pt: 17, color: c.muted });
  notes(s, ["2.838 örnekte BiGRU 5 yanlış, LR 9 yanlış yapıyor. Bu küçük farkı üstünlük iddiası olarak abartma.", "Stres grubunda veri sağlayıcısının hata etiketi kullanıldı. İki grup arasındaki fark kontrollü bir nedensel test değildir."], [src.metric, src.data]);
}
{
  const s = page("SONUÇLAR", "Hatalar niyetler arasında ve kapsam dışında", "BiGRU’nun yazım hatası testindeki en sık üç karışıklık yönü.", "Kaynak · results/analysis.json ve results/typo_stress_predictions.json");
  table(s, ["Gerçek niyet", "Tahmin", "Adet"], analysis.errors.typo_stress.slice(0, 3).map(r => [r.true, r.prediction, String(r.count)]), [488, 476, 180], 216);
  block(s, "Ana testte bir örnek", "track_order → track_refund. Aynı ‘takip’ ifadesi farklı nesnelere bağlanabiliyor.", 68, 458, 536, 96);
  block(s, "Eşik stres grubunda 27 mesajı durdurdu", "4.674 mesaj geçti. Bunlarda doğruluk %92,81 oldu. Kapsam dışı davranış ayrı ölçülmeli.", 658, 458, 553, 96);
  notes(s, ["Bilinmeyen yazımlar <unk> ile birleştiriliyor. Bunun etkisi bu çalışmada ayrı deneyle izole edilmedi.", "Puan eşiği 4.701 stres mesajının yalnızca 27'sini insan incelemesine bıraktı."], [src.metric]);
}
{
  const s = page("CANLI DEMO", "Ödeme sorusu doğru bilgi bölümüne gidiyor", "Gradio · http://127.0.0.1:7862 · Model ve tahmin yerelde çalışır.", "Kaynak · Yerel Gradio /route doğrulaması ve results/analysis.json");
  block(s, "1  Ödeme yöntemini sor", "Can I pay with a debit card?", 68, 230, 527, 66);
  block(s, "2  Niyet ve bilgi filtresini aç", "check_payment_methods · %79,76\nretrieval_filter.category = PAYMENT", 660, 230, 552, 95);
  box(s, 68, 425, 1144, 112, c.light);
  write(s, "Second example", "Where is my refund? → track_refund → REFUND", 95, 453, 1084, 46, { pt: 22, bold: true });
  notes(s, ["Sunumdan önce proje klasöründe python app.py çalıştır.", "Ödeme örneğini yapıştır ve Yönlendir. Top-3 skorlarını ve JSON filtresini göster. Ardından iade örneğini çalıştır.", "Üretilen çıktı bir kategori filtresidir. Gerçek müşteri verisine bağlanan bir işlem yapılmaz."], [src.metric]);
}
{
  const s = page("CANLI DEMO", "Hava durumu sorusu hatalı yönlendiriliyor", "Kapsam dışı örnek, skor eşiğinin hangi durumda yetersiz kaldığını gösteriyor.", "Kaynak · Yerel Gradio /route doğrulaması · Larson ve ark., 2019");
  box(s, 68, 221, 1144, 123, c.dark);
  write(s, "Out-of-scope prompt", "What is the weather in Rome this weekend?", 95, 240, 1086, 40, { pt: 22, bold: true, color: c.white });
  write(s, "Observed result", "check_refund_policy · %64,24 · REFUND rotasına geçti", 95, 290, 1086, 33, { pt: 17, color: c.quiet });
  block(s, "Bu sürümün sınırı", "Sınıf içi validation ile seçilen %30 eşik, bu kapsam dışı mesajı insan incelemesine bırakmadı.", 68, 408, 536, 103);
  block(s, "Bir sonraki deney", "Ayrı kapsam dışı veriyle karar eşiğini değerlendir. Yazım hataları için karakter veya subword temsili dene.", 658, 408, 553, 103);
  notes(s, ["Hava durumu mesajını canlı gir ve yanlış rotayı açıkça göster. Altı demo örneğini istatistiksel OOD sonucu olarak sunma.", "BizPilot üretim entegrasyonundan önce gerçek veri ve kapsam dışı hata oranı gerekli."], [src.metric, src.larson]);
}

const temp = path.join(root, ".cache", "slides");
const out = path.join(root, "output");
await fs.mkdir(temp, { recursive: true });
await fs.mkdir(out, { recursive: true });
for (const [i, slide] of deck.slides.items.entries()) {
  const blob = await deck.export({ slide, format: "png", scale: 1 });
  await fs.writeFile(path.join(temp, `slide-${String(i + 1).padStart(2, "0")}.png`), new Uint8Array(await blob.arrayBuffer()));
}
const rawPath = path.join(temp, "candidate.pptx");
const candidatePath = path.join(temp, "candidate-styled.pptx");
const finalPath = path.join(out, "BizPilot_Donem_Projesi.pptx");
await (await PresentationFile.exportPptx(deck)).save(rawPath);
execFileSync(python, [path.join(root, "style_chart_workbook.py"), rawPath, candidatePath], { stdio: "inherit" });
const receipt = await helpers.finalizePresentation({ workspaceDir: root, candidatePath, finalPath,
  pythonExecutable: python, maxTotalSlideCount: 10, explicitTotalSlideCount: 10,
  integrityValidatorPath: path.join(skill, "container_tools/inspect_presentation_package_integrity.py"),
  layoutValidatorPath: path.join(skill, "container_tools/inspect_presentation_layout_geometry.py"),
  layoutArgs: ["--expected-slide-size-emu", "12192000,6858000"],
  fontPolicy: { basis: "design", families: [FONT] }, verifyArtifactToolImport: true,
  requiredNativeChartOwnerSlides: [6],
  receiptPath: path.join(temp, "validation.json") });
console.log(JSON.stringify(receipt, null, 2));

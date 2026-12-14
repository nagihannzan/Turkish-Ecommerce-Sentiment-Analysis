import pandas as pd
import string
import math

comments = [
    {"id": 1, "product": "Bluetooth Kulaklık", "text": "Ses kalitesi harika, bağlantı hemen kuruldu ve kullanımı çok rahat.", "label": "pozitif"},
    {"id": 2, "product": "Bluetooth Kulaklık", "text": "Şarjı çok hızlı bitiyor, mikrofonu da kötü.", "label": "negatif"},
    {"id": 3, "product": "Kablosuz Mouse", "text": "Tasarımı güzel, elde rahat duruyor ve tıklamaları sessiz.", "label": "pozitif"},
    {"id": 4, "product": "Kablosuz Mouse", "text": "İki gün sonra bozuldu, bağlantı sürekli kopuyor.", "label": "negatif"},
    {"id": 5, "product": "Termos", "text": "Gerçekten çok başarılı, sıcaklığı uzun süre koruyor.", "label": "pozitif"},
    {"id": 6, "product": "Termos", "text": "Kapak kısmı akıtıyor ve malzeme kalitesi kötü hissettiriyor.", "label": "negatif"},
    {"id": 7, "product": "Telefon Kılıfı", "text": "Ürünün rengi çok güzel, tam uydu, beklediğim gibi geldi.", "label": "pozitif"},
    {"id": 8, "product": "Telefon Kılıfı", "text": "Fotoğraftaki gibi değil, kenarları gevşek ve kalitesiz.", "label": "negatif"},
    {"id": 9, "product": "Masa Lambası", "text": "Kurulumu kolay, ışığı yeterli ve şık görünüyor.", "label": "pozitif"},
    {"id": 10, "product": "Masa Lambası", "text": "Açma kapama düğmesi bazen çalışmıyor, ürün hayal kırıklığı oldu.", "label": "negatif"},
    {"id": 11, "product": "Suluk", "text": "Taşıması kolay, kaliteli ve sızdırmıyor.", "label": "pozitif"},
    {"id": 12, "product": "Suluk", "text": "Kapağı çok zor kapanıyor ve plastik kokusu var.", "label": "negatif"}
]

df = pd.DataFrame(comments)

def veri_dogrula(df):
    df.info()
    df = df.drop_duplicates(subset="id", keep="first").copy()
    inv_prod = df[df["product"].isna() | (df["product"].str.strip() == "")]
    if not inv_prod.empty:
        print("Product boş olamaz.")
        df = df.drop(inv_prod.index)

    inv_text = df[df["text"].isna() | (df["text"].str.strip() == "")]
    if not inv_text.empty:
        print("Text boş olamaz.")
        df = df.drop(inv_text.index)

    inv_label = df[~df["label"].isin(["pozitif", "negatif"])]
    if not inv_label.empty:
        print("Label yalnızca pozitif veya negatif olabilir.")
        df = df.drop(inv_label.index)
    return df

def metin_onisleme(df):
    def clean_text(text):
        text = text.lower()
        temizlenmis_text = text.translate(str.maketrans("", "", string.punctuation))
        return temizlenmis_text
    def tokenize(text):
        tokens = text.split()
        return tokens
    def remove_stopwords(tokens):
        stop_words = {"ve", "ile", "da", "de", "ama", "çok", "bir", "bu", "şu", "için", "gibi", "daha", "mi", "mı", "mu", "mü", "hem", "ya", "veya"}
        return [word for word in tokens if word not in stop_words]
    def normalize_tokens(tokens):
        ekler = [
            "lardan", "lerden",
            "ları", "leri",
            "ların", "lerin",
            "dan", "den",
            "tan", "ten",
            "lar", "ler",
            "lık", "lik", "luk", "lük",
            "ım", "im", "um", "üm",
            "ı", "i", "u", "ü",
            "a", "e"
        ]
        normalized_tokens = []
        for kelime in tokens:
            for ek in sorted(ekler, key=len, reverse=True):
                if (kelime.endswith(ek) and len(kelime) - len(ek) >= 3):
                    kelime = kelime[:-len(ek)]
                    break
            normalized_tokens.append(kelime)
        return normalized_tokens

    def preprocess_text(text):
        cleaned_text = clean_text(text)
        tokens = tokenize(cleaned_text)
        words = remove_stopwords(tokens)
        normalized_words = normalize_tokens(words)
        return normalized_words

    df["tokens"] = df["text"].apply(preprocess_text)
    return df

def build_vocabulary(processed_comments):
    vocabulary = set()
    for comment in processed_comments:
        for word in comment:
            vocabulary.add(word)
    return sorted(vocabulary)

def vectorize_bow(processed_tokens, vocabulary):
    bow_vector = []
    for word in vocabulary:
        count = processed_tokens.count(word)
        bow_vector.append(count)
    return bow_vector

def calculate_word_sentiment_scores(data):

    positive_counts = {}
    negative_counts = {}

    positive_total = 0
    negative_total = 0

    vocabulary = set()

    # Pozitif ve negatif kelime sayılarını hesaplama
    for _, row in data.iterrows():

        tokens = row["tokens"]
        label = row["label"]

        for word in tokens:

            vocabulary.add(word)

            if label == "pozitif":
                positive_counts[word] = positive_counts.get(word, 0) + 1
                positive_total += 1

            elif label == "negatif":
                negative_counts[word] = negative_counts.get(word, 0) + 1
                negative_total += 1

    # Her kelime için sentiment skoru hesaplama
    word_scores = {}

    vocab_size = len(vocabulary)

    for word in vocabulary:

        positive_prob = (
            positive_counts.get(word, 0) + 1
        ) / (positive_total + vocab_size)

        negative_prob = (
            negative_counts.get(word, 0) + 1
        ) / (negative_total + vocab_size)

        score = math.log(positive_prob / negative_prob)

        word_scores[word] = score

    return word_scores

def predict_sentiment(tokens, word_scores):

    total_score = 0

    for word in tokens:

        score = word_scores.get(word, 0)

        total_score += score

    if total_score >= 0:
        return "pozitif"

    else:
        return "negatif"

def explain_prediction(tokens, word_scores):

    contributions = []

    for word in tokens:

        score = word_scores.get(word, 0)

        contributions.append({
            "word": word,
            "score": score
        })

    contributions = sorted(
        contributions,
        key=lambda x: abs(x["score"]),
        reverse=True
    )

    return contributions

def evaluate_predictions(data, word_scores):

    correct = 0
    predictions = []

    for _, row in data.iterrows():

        tokens = row["tokens"]
        actual_label = row["label"]

        predicted_label = predict_sentiment(
            tokens,
            word_scores
        )

        predictions.append(predicted_label)

        if actual_label == predicted_label:
            correct += 1

    accuracy = correct / len(data)

    print("Doğru tahmin sayısı:", correct)
    print("Toplam yorum sayısı:", len(data))
    print("Accuracy:", round(accuracy, 4))

    return predictions

def summarize_by_product(data, predictions):

    result = data[["product"]].copy()

    result["prediction"] = predictions

    summary = result.groupby(
        ["product", "prediction"]
    ).size().unstack(fill_value=0)

    if "pozitif" not in summary.columns:
        summary["pozitif"] = 0

    if "negatif" not in summary.columns:
        summary["negatif"] = 0

    summary["toplam_yorum"] = (
        summary["pozitif"] + summary["negatif"]
    )

    summary["pozitif_oran"] = (
        summary["pozitif"] / summary["toplam_yorum"] * 100
    )

    summary["negatif_oran"] = (
        summary["negatif"] / summary["toplam_yorum"] * 100
    )

    return summary.reset_index()

def get_top_keywords(word_scores, top_n=5):

    sorted_words = sorted(
        word_scores.items(),
        key=lambda x: x[1],
        reverse=True
    )

    positive_keywords = [
        (word, score)
        for word, score in sorted_words
        if score > 0
    ][:top_n]

    negative_keywords = [
        (word, score)
        for word, score in sorted_words
        if score < 0
    ]

    negative_keywords = negative_keywords[-top_n:]
    negative_keywords.reverse()

    return {
        "pozitif": positive_keywords,
        "negatif": negative_keywords
    }

df = veri_dogrula(df)
df = metin_onisleme(df)
processed_comments = df["tokens"].tolist()
vocabulary = build_vocabulary(processed_comments)

print("\nVocabulary:")
print(vocabulary)
print("\nToplam benzersiz kelime:")
print(len(vocabulary))

bow_vectors = [vectorize_bow(comment, vocabulary) for comment in processed_comments]
print("\nBoW Vektörleri:")
for vector in bow_vectors:
    print(vector)
bow_df = pd.DataFrame(
    bow_vectors,
    columns=vocabulary
)

print("\nBoW Matrisi:")
print(bow_df)

bow_df["label"] = df["label"].values

print("\nEtiketli BoW Matrisi:")
print(bow_df)
word_scores = calculate_word_sentiment_scores(df)

print("\nKelime Duygu Skorları:")

for word, score in sorted(
    word_scores.items(),
    key=lambda x: x[1],
    reverse=True
):
    print(word, round(score, 4))

print("\nYorum Tahminleri:")

for _, row in df.iterrows():

    tokens = row["tokens"]

    prediction = predict_sentiment(
        tokens,
        word_scores
    )

    print("\nÜrün:", row["product"])
    print("Yorum:", row["text"])
    print("Gerçek Etiket:", row["label"])
    print("Tahmin:", prediction)

    explanation = explain_prediction(
        tokens,
        word_scores
    )

    print("Kelime Katkıları:")

    for item in explanation:
        print(item["word"], round(item["score"], 4))
predictions = evaluate_predictions(
    df,
    word_scores
)
product_summary = summarize_by_product(
    df,
    predictions
)

print("\nÜrün Bazlı Duygu Özeti:")
print(product_summary)

top_keywords = get_top_keywords(
    word_scores,
    top_n=5
)

print("\nEn Güçlü Pozitif Kelimeler:")

for word, score in top_keywords["pozitif"]:
    print(word, round(score, 4))


print("\nEn Güçlü Negatif Kelimeler:")

for word, score in top_keywords["negatif"]:
    print(word, round(score, 4))

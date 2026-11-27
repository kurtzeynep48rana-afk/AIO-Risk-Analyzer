
import streamlit as st
import pandas as pd
from pathlib import Path
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# --------------------------------------------------
# 1. SAYFA AYARLARI
# --------------------------------------------------

st.set_page_config(
    page_title="AIO Risk Analyzer",
    page_icon="🔎",
    layout="wide"
)

EXCEL_PATH = Path(__file__).parent / "data" / "risk_verileri.xlsx"

st.title("🔎 AIO Risk Analyzer")
st.subheader("AI Overview Zero-Click Risk Analiz Sistemi")

st.markdown(
    "Araştırma gözlemlerinden yararlanarak arama sorgularının "
    "sıfır tıklama riskini değerlendiren prototip."
)

# --------------------------------------------------
# 2. VERİ SETİNİ YÜKLEME VE KONTROL
# --------------------------------------------------

if not EXCEL_PATH.exists():
    st.error(
        "Excel dosyası bulunamadı. "
        "risk_verileri.xlsx dosyasının data klasöründe "
        "olduğunu kontrol edin."
    )
    st.stop()

try:
    df = pd.read_excel(
        EXCEL_PATH,
        sheet_name="Sorgu Verisi"
    )
except Exception as error:
    st.error(
        "Excel dosyası okunamadı. Dosyanın bozuk olmadığını "
        "ve 'Sorgu Verisi' sayfasının bulunduğunu kontrol edin."
    )
    st.caption(f"Teknik ayrıntı: {error}")
    st.stop()

required_columns = [
    "Sorgu",
    "Sektör",
    "Arama Amacı",
    "Risk Skoru (0-100)",
    "Risk Skoru (SERP'li senaryo)",
    "AI Overview Göründü mü?"
]

missing_columns = [
    column for column in required_columns
    if column not in df.columns
]

if missing_columns:
    st.error(
        "Veri setinde gerekli sütunlar eksik: "
        + ", ".join(missing_columns)
    )
    st.stop()

# Risk puanlarını sayısal formata dönüştür
df["Risk Skoru (0-100)"] = pd.to_numeric(
    df["Risk Skoru (0-100)"],
    errors="coerce"
)

df["Risk Skoru (SERP'li senaryo)"] = pd.to_numeric(
    df["Risk Skoru (SERP'li senaryo)"],
    errors="coerce"
)

# Sorgu, sektör, arama amacı ve ana risk puanı eksik
# olan kayıtları analiz dışında bırak
df = df.dropna(
    subset=[
        "Sorgu",
        "Sektör",
        "Arama Amacı",
        "Risk Skoru (0-100)"
    ]
).copy()

# Boş metinleri temizle
for column in ["Sorgu", "Sektör", "Arama Amacı"]:
    df[column] = df[column].astype(str).str.strip()

df = df[
    (df["Sorgu"] != "")
    & (df["Sektör"] != "")
    & (df["Arama Amacı"] != "")
].copy()

# Geçerli risk puanı aralığını kontrol et
df = df[
    df["Risk Skoru (0-100)"].between(0, 100)
].copy()

if df.empty:
    st.error(
        "Analiz için kullanılabilecek geçerli veri bulunamadı. "
        "Excel dosyasındaki sorgu ve risk puanlarını kontrol edin."
    )
    st.stop()

st.success(
    f"Araştırma veri seti sisteme bağlandı. "
    f"Analiz edilebilir kayıt sayısı: {len(df)}"
)


# --------------------------------------------------
# 3. RİSK SEVİYESİ
# --------------------------------------------------

def risk_level(score):
    if score >= 93:
        return "Yüksek"
    elif score >= 80:
        return "Orta"
    else:
        return "Düşük"


# --------------------------------------------------
# 4. SORGU ANALİZİ ALANI
# --------------------------------------------------

st.header("🔍 Sorgu Analizi")

query = st.text_input(
    "Analiz edilecek sorguyu yazın:",
    placeholder="Örnek: En iyi kablosuz kulaklık hangisi?"
)

analysis_mode = st.radio(
    "Analiz türü",
    [
        "Mevcut gözlemi incele",
        "Yeni sorgu için referans risk tahmini"
    ],
    horizontal=True
)


# --------------------------------------------------
# 5. MEVCUT GÖZLEMİ İNCELE
# --------------------------------------------------

if analysis_mode == "Mevcut gözlemi incele":

    if st.button("Gözlemleri İncele", type="primary"):

        if not query.strip():
            st.warning("Lütfen bir sorgu girin.")

        else:
            matches = df[
                df["Sorgu"].str.casefold()
                == query.strip().casefold()
            ].copy()

            if matches.empty:
                st.warning(
                    "Bu sorgu veri setinde bulunamadı. "
                    "Yeni sorgu tahmini modunu kullanabilirsiniz."
                )

            else:
                avg_risk = matches[
                    "Risk Skoru (0-100)"
                ].mean()

                avg_serp = matches[
                    "Risk Skoru (SERP'li senaryo)"
                ].mean()

                aio_rate = (
                    matches["AI Overview Göründü mü?"]
                    .astype(str)
                    .str.strip()
                    .str.casefold()
                    .eq("evet")
                    .mean() * 100
                )

                c1, c2, c3 = st.columns(3)

                c1.metric(
                    "Ana Risk Ortalaması",
                    f"{avg_risk:.2f}/100"
                )

                c2.metric(
                    "SERP'li Senaryo",
                    (
                        f"{avg_serp:.2f}/100"
                        if pd.notna(avg_serp)
                        else "Hesaplanamadı"
                    )
                )

                c3.metric(
                    "AIO Görülme Oranı",
                    f"%{aio_rate:.1f}"
                )

                st.subheader("Risk Değerlendirmesi")

                st.metric(
                    "Risk Seviyesi",
                    risk_level(avg_risk)
                )

                st.progress(
                    min(max(round(avg_risk), 0), 100)
                )

                st.subheader("Gözlem Kayıtları")

                st.dataframe(
                    matches,
                    use_container_width=True,
                    hide_index=True
                )


# --------------------------------------------------
# 6. YENİ SORGU İÇİN BENZERLİK TABANLI TAHMİN
# --------------------------------------------------

else:

    sector_options = sorted(
        df["Sektör"].dropna().unique().tolist()
    )

    intent_options = [
        "Bilgi Edinme",
        "Karşılaştırmalı Değerlendirme",
        "Ticari Araştırma",
        "İşlem Odaklı"
    ]

    if not sector_options:
        st.warning("Veri setinde geçerli sektör bulunamadı.")
        st.stop()

    selected_sector = st.selectbox(
        "Sorgunun sektörünü seçin:",
        sector_options
    )

    selected_intent = st.selectbox(
        "Sorgunun arama amacını seçin:",
        intent_options
    )

    if st.button(
        "Benzerlik Tabanlı Risk Analizi",
        type="primary"
    ):

        if not query.strip():
            st.warning("Lütfen bir sorgu yazın.")

        else:

            # Her sorgunun ortalama risk skorunu hesapla
            query_means = (
                df.groupby(
                    ["Sorgu", "Sektör", "Arama Amacı"],
                    dropna=False
                )["Risk Skoru (0-100)"]
                .mean()
                .reset_index()
            )

            # Yalnızca seçilen sektör
            sector_group = query_means[
                query_means["Sektör"] == selected_sector
            ].copy()

            # Tam olarak aynı sorguyu tahmin havuzundan çıkar
            sector_group = sector_group[
                sector_group["Sorgu"].str.casefold()
                != query.strip().casefold()
            ].copy()

            if sector_group.empty:

                st.warning(
                    "Bu sektör içinde tahmin için kullanılabilecek "
                    "farklı geçmiş sorgu bulunamadı."
                )

            else:

                # Türkçe sorgular için karakter n-gram TF-IDF
                vectorizer = TfidfVectorizer(
                    analyzer="char_wb",
                    ngram_range=(2, 5)
                )

                texts = sector_group["Sorgu"].astype(str).tolist()

                try:
                    tfidf_matrix = vectorizer.fit_transform(
                        texts + [query.strip()]
                    )

                    similarity_scores = cosine_similarity(
                        tfidf_matrix[-1],
                        tfidf_matrix[:-1]
                    ).flatten()

                except ValueError:
                    st.warning(
                        "Girilen sorgu ile geçmiş sorgular arasında "
                        "benzerlik hesabı yapılamadı. "
                        "Daha açıklayıcı bir sorgu deneyin."
                    )
                    st.stop()

                sector_group["Benzerlik"] = similarity_scores

                # Benzerlik eşiği
                threshold = 0.15

                # Öncelikli arama amacı eşleşmeleri
                primary_group = sector_group[
                    sector_group["Arama Amacı"] == selected_intent
                ].copy()

                primary_eligible = primary_group[
                    primary_group["Benzerlik"] >= threshold
                ].copy()

                # Öncelikli grupta en az 2 eşleşme varsa onu kullan
                if len(primary_eligible) >= 2:

                    eligible_group = primary_eligible.copy()
                    analysis_scope = "Seçilen arama amacı"
                    fallback_used = False

                else:

                    # Aynı sektörde diğer arama amaçlarını
                    # tamamlayıcı aday olarak değerlendir
                    other_intents = sector_group[
                        sector_group["Arama Amacı"] != selected_intent
                    ].copy()

                    other_eligible = other_intents[
                        other_intents["Benzerlik"] >= threshold
                    ].copy()

                    eligible_group = pd.concat(
                        [primary_eligible, other_eligible],
                        ignore_index=True
                    )

                    fallback_used = len(other_eligible) > 0

                    if fallback_used:
                        analysis_scope = (
                            "Seçilen arama amacı ve aynı sektörde "
                            "diğer arama amaçları"
                        )
                    else:
                        analysis_scope = "Seçilen arama amacı"

                # En fazla 5 eşleşme kullan
                eligible_group = eligible_group.sort_values(
                    "Benzerlik",
                    ascending=False
                ).head(5).copy()

                # Hiç uygun eşleşme yoksa
                if eligible_group.empty:

                    st.warning(
                        "Minimum %15 benzerlik kriterini sağlayan "
                        "geçmiş sorgu bulunamadı. Risk tahmini üretilemedi."
                    )

                    top_five = sector_group.sort_values(
                        "Benzerlik",
                        ascending=False
                    ).head(5).copy()

                    display_top = top_five[
                        [
                            "Sorgu",
                            "Arama Amacı",
                            "Risk Skoru (0-100)",
                            "Benzerlik"
                        ]
                    ].copy()

                    display_top["Benzerlik (%)"] = (
                        display_top["Benzerlik"] * 100
                    ).round(2)

                    display_top = display_top.drop(
                        columns=["Benzerlik"]
                    )

                    st.subheader("En Benzer Geçmiş Sorgular")

                    st.dataframe(
                        display_top,
                        use_container_width=True,
                        hide_index=True
                    )

                else:

                    # Benzerlik ağırlıklı risk hesabı
                    weights = eligible_group["Benzerlik"].values

                    estimated_score = (
                        eligible_group[
                            "Risk Skoru (0-100)"
                        ].values * weights
                    ).sum() / weights.sum()

                    # Sonuç göstergeleri
                    c1, c2, c3 = st.columns(3)

                    c1.metric(
                        "Referans Risk Puanı",
                        f"{estimated_score:.2f}/100"
                    )

                    c2.metric(
                        "Risk Seviyesi",
                        risk_level(estimated_score)
                    )

                    c3.metric(
                        "Analiz Edilen Benzer Sorgu",
                        len(eligible_group)
                    )

                    st.progress(
                        min(max(round(estimated_score), 0), 100)
                    )

                    st.subheader("Analiz Bilgileri")

                    st.write("**Girilen sorgu:**", query)
                    st.write("**Seçilen sektör:**", selected_sector)
                    st.write("**Seçilen arama amacı:**", selected_intent)
                    st.write("**Eşleşme kapsamı:**", analysis_scope)
                    st.write("**Benzerlik eşiği:**", "%15")

                    if fallback_used:
                        st.warning(
                            "Seçilen arama amacı içinde yeterli eşleşme "
                            "bulunamadığı için aynı sektördeki diğer "
                            "arama amaçları da tamamlayıcı olarak kullanıldı."
                        )

                    if len(eligible_group) == 1:
                        st.warning(
                            "Tahmin yalnızca 1 geçmiş sorguya "
                            "dayanmaktadır. Bu nedenle veri desteği "
                            "sınırlıdır ve sonuç dikkatle değerlendirilmelidir."
                        )

                    elif len(eligible_group) >= 2:
                        st.info(
                            "Tahmin birden fazla geçmiş sorgunun "
                            "benzerlik ağırlıklı risk skorları "
                            "kullanılarak hesaplanmıştır."
                        )

                    # Eşleşmeleri göster
                    st.subheader(
                        "Risk Hesabına Dahil Edilen Benzer Sorgular"
                    )

                    display_group = eligible_group[
                        [
                            "Sorgu",
                            "Arama Amacı",
                            "Risk Skoru (0-100)",
                            "Benzerlik"
                        ]
                    ].copy()

                    display_group["Benzerlik (%)"] = (
                        display_group["Benzerlik"] * 100
                    ).round(2)

                    display_group = display_group.drop(
                        columns=["Benzerlik"]
                    )

                    st.dataframe(
                        display_group,
                        use_container_width=True,
                        hide_index=True
                    )

                    st.success(
                        "Referans risk tahmini, minimum benzerlik "
                        "kriterini sağlayan geçmiş sorgular "
                        "kullanılarak hesaplandı."
                    )

                    st.caption(
                        "Bu sonuç gerçek zamanlı Google AI Overview "
                        "gözlemi değildir. TF-IDF ve Cosine Similarity "
                        "kullanılarak araştırma verisindeki benzer "
                        "sorgulardan üretilen referans risk tahminidir. "
                        "Metinsel benzerlik, anlamsal benzerlik "
                        "garantisi değildir."
                    )


# --------------------------------------------------
# 7. ARAŞTIRMA VERİ SETİ
# --------------------------------------------------

st.divider()

with st.expander("Araştırma veri setini görüntüle"):

    st.dataframe(
        df,
        use_container_width=True,
        hide_index=True
    )

st.caption(
    "AIO Risk Analyzer | YBS Proje Prototipi"
)

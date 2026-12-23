# Combined Cycle Power Plant regression experiment.
# Companion script to the notebook.

def main():
    import numpy as np
    import pandas as pd
    import matplotlib.pyplot as plt

    from sklearn.model_selection import train_test_split, GridSearchCV, cross_validate, KFold
    from sklearn.preprocessing import StandardScaler, MinMaxScaler
    from sklearn.pipeline import Pipeline
    from sklearn.ensemble import RandomForestRegressor
    from sklearn.svm import SVR
    from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

    RANDOM_STATE = 42
    pd.set_option("display.max_rows", 60)
    plt.rcParams["figure.dpi"] = 100

    dosya_yolu = "data/CCPP/Folds5x2_pp.xlsx"

    excel = pd.ExcelFile(dosya_yolu)
    print("Çalışma sayfaları:", excel.sheet_names)

    veri = pd.read_excel(excel, sheet_name=0)
    print("Kullanılan sayfa:", excel.sheet_names[0])
    print("Satır ve sütun sayısı:", veri.shape)

    veri.head(40)

    veri.info()

    print(veri.describe().T)

    istatistik = pd.DataFrame({
        "Ortalama": veri.mean(),
        "Medyan": veri.median(),
        "Mod": veri.mode().iloc[0],
        "Std. sapma": veri.std(),
        "Min": veri.min(),
        "Max": veri.max(),
    }).round(2)
    print(istatistik)

    kategorik_sutunlar = veri.select_dtypes(include=["object", "category"]).columns.tolist()
    print("Kategorik sütunlar:", kategorik_sutunlar if kategorik_sutunlar else "Yok")
    print()
    print("Her sütundaki farklı değer sayısı:")
    print(veri.nunique())

    print("Eksik değer sayıları:")
    print(veri.isnull().sum())
    print()
    print("Tekrarlanan satır sayısı:", veri.duplicated().sum())

    veri[veri.duplicated(keep=False)].sort_values(list(veri.columns)).head(10)

    kontroller = {
        "RH %0-100 dışında": ((veri["RH"] < 0) | (veri["RH"] > 100)).sum(),
        "AP <= 0": (veri["AP"] <= 0).sum(),
        "V <= 0": (veri["V"] <= 0).sum(),
        "PE <= 0": (veri["PE"] <= 0).sum(),
        "AT -50 ile 60 dışında": ((veri["AT"] < -50) | (veri["AT"] > 60)).sum(),
    }
    pd.Series(kontroller, name="Hatalı kayıt sayısı")

    fig, eksenler = plt.subplots(1, 5, figsize=(16, 4))
    for eksen, sutun in zip(eksenler, veri.columns):
        eksen.boxplot(veri[sutun])
        eksen.set_title(sutun)
    plt.suptitle("Değişkenlerin kutu grafikleri")
    plt.tight_layout()
    plt.show()

    df = veri.copy()

    print("%100'ü aşan RH kaydı:", (df["RH"] > 100).sum())
    df["RH"] = df["RH"].clip(upper=100)
    print("Düzeltme sonrası en büyük RH:", df["RH"].max())

    onceki = len(df)
    df = df.drop_duplicates().reset_index(drop=True)
    print("Silinen tekrarlanan satır:", onceki - len(df))
    print("Temizlenmiş veri boyutu:", df.shape)
    print("Orijinal veri boyutu (değişmedi):", veri.shape)

    df.hist(bins=40, figsize=(15, 8), layout=(2, 3), edgecolor="black")
    plt.suptitle("Değişkenlerin histogramları")
    plt.tight_layout()
    plt.show()

    korelasyon = df.corr()

    fig, eksen = plt.subplots(figsize=(7, 6))
    resim = eksen.imshow(korelasyon, cmap="coolwarm", vmin=-1, vmax=1)
    eksen.set_xticks(range(len(korelasyon.columns)))
    eksen.set_yticks(range(len(korelasyon.columns)))
    eksen.set_xticklabels(korelasyon.columns)
    eksen.set_yticklabels(korelasyon.columns)
    for i in range(len(korelasyon)):
        for j in range(len(korelasyon)):
            eksen.text(j, i, f"{korelasyon.iloc[i, j]:.2f}", ha="center", va="center")
    fig.colorbar(resim)
    eksen.set_title("Korelasyon matrisi")
    plt.show()

    print("PE ile korelasyonlar:")
    print(korelasyon["PE"].drop("PE").sort_values())

    girdiler = ["AT", "V", "AP", "RH"]
    fig, eksenler = plt.subplots(1, 4, figsize=(18, 4))
    for eksen, sutun in zip(eksenler, girdiler):
        eksen.scatter(df[sutun], df["PE"], s=3, alpha=0.3)
        eksen.set_xlabel(sutun)
        eksen.set_ylabel("PE (MW)")
        eksen.set_title(f"{sutun} - PE  (r = {korelasyon.loc[sutun, 'PE']:.2f})")
    plt.tight_layout()
    plt.show()

    X = df[girdiler]
    y = df["PE"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_STATE
    )
    print("Eğitim kümesi:", X_train.shape, " Test kümesi:", X_test.shape)

    kfold = KFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)

    olcekleyiciler = {
        "Ölçekleme (StandardScaler)": StandardScaler(),
        "Normalizasyon (MinMaxScaler)": MinMaxScaler(),
    }

    olcek_sonuclari = []
    for ad, olcekleyici in olcekleyiciler.items():
        boru = Pipeline([("olcek", olcekleyici), ("model", SVR())])
        cv = cross_validate(boru, X_train, y_train, cv=kfold,
                            scoring=["r2", "neg_root_mean_squared_error"])
        olcek_sonuclari.append({
            "Yöntem": ad,
            "CV R2": cv["test_r2"].mean(),
            "CV RMSE": -cv["test_neg_root_mean_squared_error"].mean(),
        })

    olcek_tablosu = pd.DataFrame(olcek_sonuclari).set_index("Yöntem").round(4)
    print(olcek_tablosu)

    secilen_yontem = olcek_tablosu["CV RMSE"].idxmin()
    SecilenOlcekleyici = type(olcekleyiciler[secilen_yontem])
    print("Seçilen yöntem:", secilen_yontem)

    olcek_tablosu["CV RMSE"].plot(kind="bar", color=["tab:blue", "tab:orange"], figsize=(6, 4))
    plt.ylabel("Ortalama CV RMSE (MW)")
    plt.title("SVR: Ölçekleme ve normalizasyon karşılaştırması")
    plt.xticks(rotation=0)
    plt.show()

    rf_temel = RandomForestRegressor(random_state=RANDOM_STATE, n_jobs=-1)
    cv_rf = cross_validate(rf_temel, X_train, y_train, cv=kfold,
                           scoring=["r2", "neg_root_mean_squared_error"])
    print(f"Temel RF  CV R2  : {cv_rf['test_r2'].mean():.4f}")
    print(f"Temel RF  CV RMSE: {-cv_rf['test_neg_root_mean_squared_error'].mean():.4f}")

    rf_parametreler = {
        "max_depth": [5, 6, 7, 10, None],
        "n_estimators": [100, 300],
        "min_samples_leaf": [1, 2, 4],
    }

    rf_arama = GridSearchCV(
        RandomForestRegressor(random_state=RANDOM_STATE, n_jobs=-1),
        rf_parametreler, cv=kfold, scoring="r2", n_jobs=-1,
    )
    rf_arama.fit(X_train, y_train)

    print("En iyi parametreler:", rf_arama.best_params_)
    print(f"En iyi CV R2: {rf_arama.best_score_:.4f}")
    rf_model = rf_arama.best_estimator_

    rf_cv = pd.DataFrame(rf_arama.cv_results_)
    rf_cv["derinlik"] = [
        "Sınırsız" if (d is None or pd.isna(d)) else str(int(d))
        for d in rf_cv["param_max_depth"]
    ]
    derinlik_etkisi = rf_cv.groupby("derinlik", sort=False)["mean_test_score"].max()
    print(derinlik_etkisi.round(4))

    derinlik_etkisi.plot(marker="o", figsize=(6, 4))
    plt.xlabel("max_depth")
    plt.ylabel("En iyi CV R²")
    plt.title("Random Forest: ağaç derinliğinin etkisi")
    plt.grid(alpha=0.3)
    plt.show()

    svr_temel = Pipeline([("olcek", SecilenOlcekleyici()), ("model", SVR())])
    cv_svr = cross_validate(svr_temel, X_train, y_train, cv=kfold,
                            scoring=["r2", "neg_root_mean_squared_error"])
    print(f"Temel SVR CV R2  : {cv_svr['test_r2'].mean():.4f}")
    print(f"Temel SVR CV RMSE: {-cv_svr['test_neg_root_mean_squared_error'].mean():.4f}")

    svr_parametreler = {
        "olcek": [StandardScaler(), MinMaxScaler()],
        "model__C": [10, 100, 1000],
        "model__gamma": ["scale", 0.5, 1, 2, 5],
        "model__epsilon": [1.0],
    }

    svr_arama = GridSearchCV(
        Pipeline([("olcek", SecilenOlcekleyici()), ("model", SVR())]),
        svr_parametreler, cv=kfold, scoring="r2", n_jobs=-1,
    )
    svr_arama.fit(X_train, y_train)

    print("En iyi parametreler:", svr_arama.best_params_)
    print(f"En iyi CV R2: {svr_arama.best_score_:.4f}")
    svr_model = svr_arama.best_estimator_

    svr_cv = pd.DataFrame(svr_arama.cv_results_)
    svr_cv["olcek_adi"] = svr_cv["param_olcek"].map(lambda o: type(o).__name__)
    print()
    print("Her ölçekleyicinin aramadaki en iyi CV R2 değeri:")
    print(svr_cv.groupby("olcek_adi")["mean_test_score"].max().round(4))

    rf_egitim_tahmin = rf_model.predict(X_train)
    rf_test_tahmin = rf_model.predict(X_test)

    svr_egitim_tahmin = svr_model.predict(X_train)
    svr_test_tahmin = svr_model.predict(X_test)

    ornek = pd.DataFrame({
        "Gerçek PE": y_test.values[:10],
        "RF tahmini": rf_test_tahmin[:10].round(2),
        "SVR tahmini": svr_test_tahmin[:10].round(2),
    })
    print(ornek)

    def olcutler(gercek, tahmin):
        return {
            "MAE": mean_absolute_error(gercek, tahmin),
            "RMSE": np.sqrt(mean_squared_error(gercek, tahmin)),
            "R2": r2_score(gercek, tahmin),
        }

    sonuclar = pd.DataFrame({
        ("RandomForest", "Eğitim"): olcutler(y_train, rf_egitim_tahmin),
        ("RandomForest", "Test"): olcutler(y_test, rf_test_tahmin),
        ("SVR", "Eğitim"): olcutler(y_train, svr_egitim_tahmin),
        ("SVR", "Test"): olcutler(y_test, svr_test_tahmin),
    }).T.round(4)
    print(sonuclar)

    test_sonuc = sonuclar.xs("Test", level=1)

    fig, eksenler = plt.subplots(1, 3, figsize=(15, 4))
    renkler = ["tab:green", "tab:purple"]
    for eksen, olcut in zip(eksenler, ["MAE", "RMSE", "R2"]):
        degerler = test_sonuc[olcut]
        eksen.bar(degerler.index, degerler.values, color=renkler)
        for i, d in enumerate(degerler.values):
            eksen.text(i, d, f"{d:.3f}", ha="center", va="bottom")
        eksen.set_title(f"Test {olcut}")
        if olcut == "R2":
            eksen.set_ylim(min(degerler.min() - 0.02, 0.9), 1)
    plt.suptitle("RandomForest ve SVR test performansı")
    plt.tight_layout()
    plt.show()

    rmse_tablo = sonuclar["RMSE"].unstack()
    rmse_tablo.plot(kind="bar", figsize=(7, 4), color=["tab:blue", "tab:red"])
    plt.ylabel("RMSE (MW)")
    plt.title("Eğitim ve test RMSE değerleri")
    plt.xticks(rotation=0)
    plt.show()

    fig, eksenler = plt.subplots(1, 2, figsize=(13, 5))
    for eksen, (ad, tahmin) in zip(eksenler, [("RandomForest", rf_test_tahmin), ("SVR", svr_test_tahmin)]):
        eksen.scatter(y_test, tahmin, s=6, alpha=0.4)
        sinir = [y_test.min(), y_test.max()]
        eksen.plot(sinir, sinir, "r--", label="Mükemmel tahmin (y = x)")
        eksen.set_xlabel("Gerçek PE (MW)")
        eksen.set_ylabel("Tahmin edilen PE (MW)")
        eksen.set_title(f"{ad} – Test R² = {r2_score(y_test, tahmin):.4f}")
        eksen.legend()
    plt.tight_layout()
    plt.show()

    rf_artik = y_test - rf_test_tahmin
    svr_artik = y_test - svr_test_tahmin

    plt.figure(figsize=(8, 4))
    plt.hist(rf_artik, bins=50, alpha=0.6, label="RandomForest")
    plt.hist(svr_artik, bins=50, alpha=0.6, label="SVR")
    plt.axvline(0, color="black", linestyle="--")
    plt.xlabel("Artık (MW)")
    plt.ylabel("Kayıt sayısı")
    plt.title("Test verisinde hata dağılımları")
    plt.legend()
    plt.show()

    onem = pd.Series(rf_model.feature_importances_, index=girdiler).sort_values()
    onem.plot(kind="barh", figsize=(6, 3), color="tab:green")
    plt.xlabel("Önem düzeyi")
    plt.title("Random Forest değişken önemleri")
    plt.show()
    print(onem.sort_values(ascending=False).round(4))

if __name__ == "__main__":
    main()

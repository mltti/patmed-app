import streamlit as st


def render_model_info():
    st.markdown(
        "Punktem wyjścia jest zapis struktury cząsteczki w formacie SMILES. "
        "NN MLP, RF1, XGB1 i XGB2 korzystają z odcisku palca Morgana. "
        "To wektor 2048 bitów, który koduje lokalne otoczenia atomów w promieniu do dwóch wiązań."
    )

    model_labels = {
        "NN MLP": "NN MLP",
        "RF1": "RF1",
        "XGB1": "XGB1",
        "XGB2": "XGB2",
        "RDKit": "RDKit Ensemble",
    }
    nn_tab, rf_tab, xgb1_tab, xgb2_tab, rdkit_tab = st.tabs(
        list(model_labels.values()),
        default=model_labels.get(st.session_state.get("info tab")),
    )

    with nn_tab:
        st.subheader("NN MLP (sieć neuronowa)")
        st.markdown(
            "Warstwa ukryta z 512 neuronami uczy się, które kombinacje fragmentów cząsteczki "
            "wiążą się z aktywnością wobec danego enzymu lub receptora. "
            "W czasie treningu sieć stosuje *dropout*, czyli losowo pomija część sygnałów z tej warstwy, "
            "żeby ograniczyć nadmierne dopasowanie do danych. "
            "Na wyjściu funkcja sigmoidalna daje ocenę od 0 do 1, którą aplikacja pokazuje w skali procentowej."
        )

    with rf_tab:
        st.subheader("RF1 (las losowy)")
        st.markdown(
            "Każde ze 100 drzew decyzyjnych uczy się na próbce związków losowanej ze zwracaniem. "
            "Przy wyborze każdego podziału drzewo rozważa losowy podzbiór cech odcisku Morgana. "
            "Dzięki temu drzewa mogą opierać się na różnych regułach. "
            "Las uśrednia ich oceny dla obu klas i wybiera klasę o wyższej średniej."
        )

    with xgb1_tab:
        st.subheader("XGB1 (XGBoost)")
        st.markdown(
            "Drzewa powstają kolejno w procesie zwanym wzmacnianiem gradientowym. "
            "Każde nowe drzewo uczy się korygować błędy dotychczasowego zespołu. "
            "XGB1 przewiduje do 200 drzew o maksymalnej głębokości 6 i współczynnik uczenia 0,1. "
            "Postęp na zbiorze walidacyjnym mierzy strata logarytmiczna, która silniej karze przypadki, "
            "gdy model przypisuje błędnej klasie wysokie prawdopodobieństwo."
        )

    with xgb2_tab:
        st.subheader("XGB2 (drugi wariant XGBoost)")
        st.markdown(
            "Ten wariant dopuszcza do 500 drzew o maksymalnej głębokości 10. "
            "Głębsze drzewa mogą uwzględniać więcej warunków dotyczących struktury w jednej decyzji, "
            "a niższy współczynnik uczenia (0,05) zmniejsza wagę kolejnych korekt. "
            "Do budowy każdego drzewa model losuje po 80% przykładów i cech. "
            "W walidacji wykorzystuje pole pod krzywą precyzji i czułości, które uwzględnia zarówno trafność wskazań, "
            "jak i odsetek wykrytych związków aktywnych."
        )

    with rdkit_tab:
        st.subheader("RDKit Ensemble (zespół modeli)")
        st.markdown(
            "Łączy odcisk Morgana z deskryptorami RDKit, czyli obliczonymi właściwościami całej cząsteczki, "
            "takimi jak jej masa. CatBoost, ExtraTrees i jedna sieć neuronowa korzystają z obu rodzajów cech. "
            "Druga sieć i regresja logistyczna analizują same deskryptory. "
            "Oceny tych modeli łączy dodatkowa regresja logistyczna, która uczy się na ich przewidywaniach "
            "z walidacji krzyżowej. Takie podejście nazywa się *stackingiem*. "
            "Pliki modeli RDKit dla hERG i M2 w publicznym repozytorium są kopiami modelu CYP2C19."
        )

    st.markdown(
        "W tabeli pojedynczego modelu RF1, XGB1, XGB2 i RDKit Ensemble **0%** oraz **100%** "
        "oznaczają odpowiednio przypisanie związku do klasy nieaktywnej i aktywnej. "
        "NN MLP pokazuje też wartości pośrednie."
    )

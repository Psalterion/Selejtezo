import io
import re
import numpy as np
import pandas as pd
import pdfplumber
import streamlit as st

st.set_page_config(page_title="Koca Selejtező", layout="wide")


def extract_sow_data_from_page(page, page_num):
    """Egyoldalas Cloudfarms kocakártya feldolgozása koordináta-alapon."""
    words = page.extract_words(extra_attrs=["size"])
    if not words:
        return None

    # 1. Kocaszám kinyerése (a legnagyobb betűméretű azonosító az oldal felső részén)
    top_words = [w for w in words if w["top"] < page.height * 0.25]
    sow_id = f"Ismeretlen (oldal {page_num})"
    if top_words:
        # Keresünk számot / azonosítót a legnagyobb betűmérettel
        candidates = [w for w in top_words if re.match(r"^[A-Za-z0-9\-/]+$", w["text"]) and any(c.isdigit() for c in w["text"])]
        if candidates:
            biggest = max(candidates, key=lambda w: w["size"])
            sow_id = biggest["text"]

    # 2. Táblázat fejlécének (Fialás, Élő, Ha) megkeresése
    header_fialas = None
    header_elo = None
    header_ha = None

    for w in words:
        txt = w["text"].strip()
        if txt == "Fialás":
            header_fialas = w
        elif txt == "Élő" and header_fialas and abs(w["top"] - header_fialas["top"]) < 10:
            header_elo = w
        elif txt == "Ha" and header_fialas and abs(w["top"] - header_fialas["top"]) < 10:
            header_ha = w

    # Ha esetleg más sorrendben jönnének a szavak
    if header_fialas and not header_elo:
        for w in words:
            if w["text"].strip() == "Élő" and abs(w["top"] - header_fialas["top"]) < 10:
                header_elo = w
    if header_fialas and not header_ha:
        for w in words:
            if w["text"].strip() == "Ha" and abs(w["top"] - header_fialas["top"]) < 10:
                header_ha = w

    if not header_fialas or not header_elo:
        return {
            "Oldal": page_num,
            "Kocaszám": sow_id,
            "Hiba": "Nem található a Fialás / Élő táblázat fejléc",
            "Élő_lista": [],
        }

    header_y = header_fialas["bottom"]

    # Oszlop X-határok meghatározása
    fialas_x_min = header_fialas["x0"] - 20
    fialas_x_max = header_fialas["x1"] + 25

    elo_x_min = (header_fialas["x1"] + header_elo["x0"]) / 2
    if header_ha:
        elo_x_max = (header_elo["x1"] + header_ha["x0"]) / 2
    else:
        elo_x_max = header_elo["x1"] + 25

    # Átlag sor Y-koordinátája (alsó határ, ez alatti adatokat ne vegyük fialásnak)
    atlag_y = page.height
    for w in words:
        if w["text"].strip() == "Átlag" and w["top"] > header_y:
            atlag_y = w["top"] - 2
            break

    # 3. Fialási dátumok keresése a Fialás oszlopban
    date_pattern = re.compile(r"^\d{4}-\d{2}-\d{2}$")
    farrowing_rows = []
    for w in words:
        if header_y - 2 < w["top"] < atlag_y:
            x_center = (w["x0"] + w["x1"]) / 2
            if fialas_x_min <= x_center <= fialas_x_max and date_pattern.match(w["text"].strip()):
                farrowing_rows.append(w)

    # Sorba rendezés Y koordináta szerint (időrend)
    farrowing_rows.sort(key=lambda w: w["top"])

    # 4. Minden fialási dátumhoz megkeressük a hozzá tartozó Élő értéket
    liveborn_list = []
    farrowing_dates = []
    elo_candidates = [
        w for w in words
        if header_y - 4 < w["top"] < atlag_y
        and elo_x_min <= (w["x0"] + w["x1"]) / 2 <= elo_x_max
        and w["text"].strip().isdigit()
    ]

    for f_word in farrowing_rows:
        f_y = (f_word["top"] + f_word["bottom"]) / 2
        # Legközelebbi szám az Élő oszlopban +/- 8 pt toleranciával
        matches = [e for e in elo_candidates if abs(((e["top"] + e["bottom"]) / 2) - f_y) <= 8]
        if matches:
            best_match = min(matches, key=lambda e: abs(((e["top"] + e["bottom"]) / 2) - f_y))
            liveborn_list.append(int(best_match["text"].strip()))
            farrowing_dates.append(f_word["text"].strip())

    return {
        "Oldal": page_num,
        "Kocaszám": sow_id,
        "Hiba": "",
        "Élő_lista": liveborn_list,
        "Utolsó_fialás": farrowing_dates[-1] if farrowing_dates else "",
    }


def evaluate_sow(row, params):
    """Selejtezési szabályok és trend kiértékelése."""
    live = row["Élő_lista"]
    parity = len(live)

    if parity == 0:
        return {
            "Paritás": 0,
            "Élő sorozat": "-",
            "Átlag élő": None,
            "Utolsó élő": None,
            "Zuhanás (utolsó vs előzők)": None,
            "Trend meredekség": None,
            "Csökkenő sorozat": 0,
            "Státusz": "NINCS FIALÁS",
            "Selejtezési ok": row["Hiba"] if row["Hiba"] else "Még nem fialt",
        }

    avg_live = round(float(np.mean(live)), 2)
    last_live = live[-1]
    prev_avg = float(np.mean(live[:-1])) if parity >= 2 else None
    drop = round(last_live - prev_avg, 2) if prev_avg is not None else 0.0

    # Egymást követő csökkenések száma a végéről visszafelé
    consec_drops = 0
    for i in range(parity - 1, 0, -1):
        if live[i] < live[i - 1]:
            consec_drops += 1
        else:
            break

    # Lineáris trend meredeksége az utolsó N (3 vagy 4) fialásra
    slope = None
    if parity >= 3:
        window = live[-params["trend_window"]:]
        x = np.arange(len(window))
        slope = round(float(np.polyfit(x, window, 1)[0]), 2)

    reasons = []
    status = "MARAD"

    # 1. Paritás szabály (8+ ellés -> 9. ellésbe megy)
    if parity >= params["max_parity"]:
        if avg_live >= params["parity_exc_avg"] and last_live >= params["parity_exc_last"]:
            reasons.append(f"Paritás kivétel ({parity}. ellés, de átlag {avg_live} és utolsó {last_live})")
        else:
            status = "SELEJT"
            reasons.append(f"Paritás ({parity}. ellés, 9. felé megy)")

    # 2. Első ellő szabály
    if parity == 1 and last_live < params["p1_min"]:
        status = "SELEJT"
        reasons.append(f"1. ellő < {params['p1_min']} ({last_live} élő)")

    # 3. Másod ellő szabály
    if parity == 2:
        if params["p2_strict_rising"]:
            # 2. ellés < 15 ÉS 1. ellés <= 2. ellés
            cond_p2 = last_live < params["p2_min"] and live[0] <= last_live
        else:
            # Mindkét ellés < 15
            cond_p2 = last_live < params["p2_min"] and live[0] < params["p2_min"]
        if cond_p2:
            status = "SELEJT"
            reasons.append(f"2. ellő gyenge ({live[0]} → {last_live})")

    # 4. Élveszületés trend szabály (2+ ellőknél zuhanás, 3+ ellőknél sorozat/meredekség)
    if parity >= 2 and drop <= -params["max_drop"]:
        status = "SELEJT"
        reasons.append(f"Erős zuhanás ({drop:+.1f} malac saját átlaghoz)")

    if parity >= 3:
        if consec_drops >= params["min_consec_drops"] and slope is not None and slope <= -params["min_neg_slope"]:
            status = "SELEJT"
            reasons.append(f"Romló trend ({consec_drops}x csökkenés, meredekség: {slope})")

    return {
        "Paritás": parity,
        "Élő sorozat": " → ".join(map(str, live)),
        "Átlag élő": avg_live,
        "Utolsó élő": last_live,
        "Zuhanás (utolsó vs előzők)": drop if parity >= 2 else None,
        "Trend meredekség": slope,
        "Csökkenő sorozat": consec_drops,
        "Státusz": status,
        "Selejtezési ok": " | ".join(reasons) if reasons else "-",
    }


# --- OLDALSÁV (FINOMHANGOLÁS) ---
st.sidebar.header("Selejtezési szabályok")

st.sidebar.subheader("1. Paritás")
max_parity = st.sidebar.number_input("Selejtezendő paritástól (>=)", min_value=5, max_value=12, value=8)
parity_exc_avg = st.sidebar.number_input("Kivétel: min. átlag élő", min_value=15.0, max_value=25.0, value=19.5, step=0.5)
parity_exc_last = st.sidebar.number_input("Kivétel: min. utolsó élő", min_value=12, max_value=22, value=17)

st.sidebar.subheader("2. Fiatal kocák (1–2. ellő)")
p1_min = st.sidebar.number_input("1. ellő min. élő (ez alatt selejt)", min_value=5, max_value=15, value=10)
p2_min = st.sidebar.number_input("2. ellő min. élő küszöb", min_value=10, max_value=18, value=15)
p2_strict_rising = st.sidebar.checkbox(
    "2. ellőnél csak ha az 1. ellés <= 2. ellés",
    value=False,
    help="Kikapcsolva: minden olyan 2. ellő selejt, ahol mindkét ellés a küszöb alatt van."
)

st.sidebar.subheader("3. Élveszületés trend")
max_drop = st.sidebar.slider("Zuhanás küszöb (utolsó vs korábbi átlag)", 2.0, 10.0, 4.5, 0.5)
trend_window = st.sidebar.selectbox("Trend vizsgálati ablak (utolsó N ellés)", [3, 4], index=0)
min_consec_drops = st.sidebar.number_input("Egymást követő csökkenések száma", min_value=2, max_value=4, value=2)
min_neg_slope = st.sidebar.slider("Min. negatív meredekség (malac/fialás)", 0.5, 5.0, 2.0, 0.5)

params = {
    "max_parity": max_parity,
    "parity_exc_avg": parity_exc_avg,
    "parity_exc_last": parity_exc_last,
    "p1_min": p1_min,
    "p2_min": p2_min,
    "p2_strict_rising": p2_strict_rising,
    "max_drop": max_drop,
    "trend_window": trend_window,
    "min_consec_drops": min_consec_drops,
    "min_neg_slope": min_neg_slope,
}

# --- FŐ FELÜLET ---
st.title("Koca Selejtező Elemző (Cloudfarms PDF)")

uploaded_file = st.file_uploader("Töltsd fel a kocakártyákat tartalmazó PDF fájlt", type=["pdf"])

if uploaded_file is not None:
    raw_records = []
    with st.spinner("PDF feldolgozása..."):
        with pdfplumber.open(uploaded_file) as pdf:
            total_pages = len(pdf.pages)
            progress = st.progress(0)
            for idx, page in enumerate(pdf.pages, start=1):
                rec = extract_sow_data_from_page(page, idx)
                if rec:
                    raw_records.append(rec)
                progress.progress(idx / total_pages)

    # Kiértékelés
    rows = []
    for r in raw_records:
        eval_res = evaluate_sow(r, params)
        rows.append({
            "Oldal": r["Oldal"],
            "Kocaszám": r["Kocaszám"],
            "Utolsó fialás": r.get("Utolsó_fialás", ""),
            **eval_res,
        })

    df = pd.DataFrame(rows)

    # Összesítő metrikák
    selejt_df = df[df["Státusz"] == "SELEJT"].copy()
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Feldolgozott kocák", len(df))
    c2.metric("Selejtre javasolt", len(selejt_df))
    c3.metric("Selejtezési arány", f"{(len(selejt_df) / len(df) * 100):.1f}%" if len(df) else "0%")
    c4.metric("Maradó kocák", len(df[df["Státusz"] == "MARAD"]))

    # Szűrő
    view_mode = st.radio("Megjelenítés:", ["Csak SELEJT javasoltak", "Összes koca"], horizontal=True)
    display_df = selejt_df if view_mode == "Csak SELEJT javasoltak" else df

    # Rendezés: legrosszabb zuhanás / paritás elöl
    display_df = display_df.sort_values(
        by=["Státusz", "Paritás", "Zuhanás (utolsó vs előzők)"],
        ascending=[False, False, True],
        na_position="last"
    )

    st.dataframe(display_df, use_container_width=True, hide_index=True)

    # Excel export
    output = io.BytesIO()
    with pd.ExcelWriter(output, engine="openpyxl") as writer:
        selejt_df.to_excel(writer, index=False, sheet_name="Selejt_lista")
        df.to_excel(writer, index=False, sheet_name="Osszes_koca")

    st.download_button(
        label="Selejtezési lista letöltése (Excel)",
        data=output.getvalue(),
        file_name="koca_selejtezes.xlsx",
        mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
    )

    # Hibakereső nézet, ha valamelyik oldalt nem tudta beolvasni
    errors_df = df[df["Státusz"] == "NINCS FIALÁS"]
    if not errors_df.empty:
        with st.expander(f"Ellenőrzendő / fialás nélküli oldalak ({len(errors_df)} db)"):
            st.dataframe(errors_df[["Oldal", "Kocaszám", "Selejtezési ok"]], use_container_width=True, hide_index=True)

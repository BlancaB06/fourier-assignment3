"""Streamlit presentation layer for the FFT signal and image processing suite."""

from __future__ import annotations

from pathlib import Path
import tempfile

import numpy as np
import streamlit as st

from src.application.services import (
    run_audio_denoise,
    run_cocktail_party_separation,
    run_convolution2d,
    run_epicycles_from_image,
    run_fft_roundtrip,
    run_image_compression,
    run_polynomial_multiplication,
    sample_epicycle_chain,
)
from src.application.validators import ValidationError

st.set_page_config(
    page_title="FFT Signal & Image Studio",
    layout="wide",
)


def _save_upload_to_temp(uploaded_file, suffix: str) -> Path:
    tmp_dir = Path(tempfile.gettempdir()) / "fft_studio_uploads"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    target = tmp_dir / f"upload_{uploaded_file.name if uploaded_file.name else 'input'}{suffix}"
    if not target.suffix:
        target = target.with_suffix(suffix)
    target.write_bytes(uploaded_file.getvalue())
    return target


def _parse_number_list(raw: str) -> list[float]:
    parts = [item.strip() for item in raw.split(",") if item.strip()]
    if not parts:
        raise ValidationError("Introdu cel puțin o valoare numerică.")
    return [float(item) for item in parts]


def _parse_matrix(raw: str) -> list[list[float]]:
    rows = [line.strip() for line in raw.strip().splitlines() if line.strip()]
    if not rows:
        raise ValidationError("Introdu cel puțin un rând pentru matrice.")
    matrix: list[list[float]] = []
    for row in rows:
        vals = [float(x.strip()) for x in row.split(",") if x.strip()]
        if not vals:
            raise ValidationError("Rândurile matricei nu pot fi goale.")
        matrix.append(vals)
    return matrix


def _render_fft_and_polynomials_tab() -> None:
    st.subheader("FFT Round-Trip & Înmulțirea Polinoamelor")
    col1, col2 = st.columns(2)

    with col1:
        st.markdown("**1D FFT / IFFT (Cooley–Tukey)**")
        raw_sig = st.text_input("Eșantioane semnal (separate prin virgulă)", "1, 2, 3, 4, 5")
        if st.button("Rulează FFT", key="btn_fft"):
            try:
                samples = _parse_number_list(raw_sig)
                res = run_fft_roundtrip(samples)
                spectrum = res["spectrum"]  # type: ignore[assignment]
                reconstructed = res["reconstructed"]  # type: ignore[assignment]
                st.write(
                    f"Lungime originală: **{res['original_length']}** | "
                    f"Lungime FFT (padded): **{res['fft_length']}**"
                )
                st.line_chart({"Reconstruit (real)": [float(x.real) for x in reconstructed]})
                st.bar_chart({"Magnitudine spectru": [abs(x) for x in spectrum]})
            except (ValidationError, ValueError) as exc:
                st.error(str(exc))

    with col2:
        st.markdown("**Înmulțire Polinoame (Naiv vs. FFT)**")
        raw_a = st.text_input("Polinom A (de la termenul liber)", "1, 2, 3")
        raw_b = st.text_input("Polinom B (de la termenul liber)", "4, 5")
        if st.button("Înmulțește polinoamele", key="btn_poly"):
            try:
                poly_a = _parse_number_list(raw_a)
                poly_b = _parse_number_list(raw_b)
                res = run_polynomial_multiplication(poly_a, poly_b)
                st.write("Rezultat FFT:", res["fft"])
                st.write("Rezultat Naiv:", res["naive"])
                st.json(res["benchmark"])
            except (ValidationError, ValueError) as exc:
                st.error(str(exc))

def _render_conv2d_tab() -> None:
    st.subheader("Convoluție 2D prin FFT")
    col1, col2 = st.columns(2)
    with col1:
        raw_sig = st.text_area("Matrice semnal", "1, 2, 3\n4, 5, 6\n7, 8, 9", height=120)
    with col2:
        raw_ker = st.text_area("Nucleu (kernel)", "1, 0\n0, -1", height=120)

    if st.button("Calculează convoluția 2D", key="btn_conv2d"):
        try:
            sig = _parse_matrix(raw_sig)
            ker = _parse_matrix(raw_ker)
            res = run_convolution2d(sig, ker)
            st.dataframe(np.asarray(res["result"], dtype=float))
            st.json({"speedup": res["speedup"], "benchmark": res["benchmark"]})
        except (ValidationError, ValueError) as exc:
            st.error(str(exc))

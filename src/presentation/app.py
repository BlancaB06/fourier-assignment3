"""Streamlit presentation layer for the FFT signal and image processing suite."""

from __future__ import annotations

from pathlib import Path
import tempfile
import matplotlib.pyplot as plt
import numpy as np
import streamlit as st
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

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

def _render_epicycles_tab() -> None:
    st.subheader("Epicicluri Fourier din Contur Alb-Negru")
    uploaded = st.file_uploader(
        "Încarcă o imagine cu contur negru pe fundal alb",
        type=["png", "jpg", "jpeg", "bmp"],
        key="epi_upload",
    )
    c1, c2, c3, c4 = st.columns(4)
    threshold = c1.slider("Prag binarizare", 1, 254, 128)
    max_points = c2.slider("Max puncte contur", 32, 1024, 256, step=32)
    max_harmonics = c3.slider("Număr armonici", 1, 256, 32)
    num_samples = c4.slider("Eșantioane reconstrucție", 32, 1024, 256, step=32)

    if uploaded is not None:
        temp_path = _save_upload_to_temp(uploaded, ".png")
        try:
            report = run_epicycles_from_image(
                temp_path,
                threshold=threshold,
                max_points=max_points,
                max_harmonics=max_harmonics,
                num_samples=num_samples,
            )
            t_norm = st.slider("Poziție temporală t ∈ [0, 1]", 0.0, 1.0, 0.0, step=0.01)
            chain, tip = sample_epicycle_chain(report.coefficients, t_norm)

            rec_x = [p[0] for p in report.reconstructed]
            rec_y = [p[1] for p in report.reconstructed]
            orig_x = [p[0] for p in report.contour]
            orig_y = [p[1] for p in report.contour]

            st.write(
                f"Puncte contur: **{len(report.contour)}** | "
                f"Armonici active: **{len(report.coefficients)}** | "
                f"Vârf curent: `({tip.real:.1f}, {tip.imag:.1f})`"
            )

            fig, ax = plt.subplots(figsize=(4.2, 4.2), dpi=110)
            ax.plot(orig_x, orig_y, linestyle="--", linewidth=1.1, label="Contur original")
            ax.plot(rec_x, rec_y, linewidth=1.6, label="Reconstrucție FFT")

            curr = 0j
            for item in report.coefficients:
                radius = float(item.amplitude)
                if radius > 0:
                    circle = plt.Circle(
                        (curr.real, curr.imag),
                        radius,
                        fill=False,
                        alpha=0.25,
                        linewidth=0.8,
                    )
                    ax.add_patch(circle)
                nxt = curr + item.coeff * np.exp(1j * 2.0 * np.pi * item.freq * t_norm)
                ax.plot(
                    [curr.real, nxt.real],
                    [curr.imag, nxt.imag],
                    linewidth=0.9,
                    alpha=0.75,
                )
                curr = nxt

            ax.scatter([tip.real], [tip.imag], s=30, zorder=5, label="Vârf (t)")
            ax.set_aspect("equal", adjustable="datalim")
            ax.invert_yaxis()
            ax.margins(0.15)
            ax.set_xlabel("x")
            ax.set_ylabel("y")
            ax.legend(bbox_to_anchor=(1.02, 1), loc="upper left", frameon=True)
            fig.tight_layout()

            plot_col, _ = st.columns([2, 1])
            with plot_col:
                st.pyplot(fig, use_container_width=False)
            plt.close(fig)

            st.caption(
                f"Lanț epicicluri la t={t_norm:.2f}: {len(chain)} vectori complecși calculați."
            )

            st.dataframe({"x_rec": rec_x[:20], "y_rec": rec_y[:20]})
            st.write("Contur original (primele 5 coordonate):", list(zip(orig_x[:5], orig_y[:5])))
        except (ValidationError, ValueError) as exc:
            st.error(str(exc))  
def _render_image_compression_tab() -> None:
    st.subheader("Compresie Imagini prin FFT 2D")
    uploaded = st.file_uploader("Încarcă imagine grayscale/RGB", type=["png", "jpg", "jpeg", "bmp"], key="comp_upload")
    c1, c2 = st.columns(2)
    keep_ratio = c1.slider("Proporție coeficienți păstrați", 0.01, 1.0, 0.2, step=0.01)
    max_size = c2.select_slider("Dimensiune maximă latură", options=[64, 128, 256, 512], value=256)

    if uploaded is not None:
        temp_path = _save_upload_to_temp(uploaded, ".png")
        out_path = temp_path.with_name(f"compressed_{temp_path.name}")
        try:
            report = run_image_compression(
                temp_path,
                keep_ratio=keep_ratio,
                max_size=max_size,
                output_path=out_path,
            )
            res = report.result
            m1, m2, m3 = st.columns(3)
            m1.metric("Rata compresie", f"{res.compression_ratio:.2f}x")
            m2.metric("MSE", f"{res.mse:.2f}")
            m3.metric("PSNR (dB)", "∞" if np.isinf(res.psnr_db) else f"{res.psnr_db:.2f}")

            ic1, ic2 = st.columns(2)
            ic1.image(np.clip(np.asarray(report.original, dtype=np.uint8), 0, 255), caption="Original (grayscale)", clamp=True)
            ic2.image(np.clip(np.asarray(res.reconstructed, dtype=np.uint8), 0, 255), caption="Reconstruit FFT", clamp=True)

            if report.output_path and report.output_path.exists():
                st.download_button(
                    "Descarcă imaginea comprimată",
                    data=report.output_path.read_bytes(),
                    file_name=report.output_path.name,
                    mime="image/png",
                )
        except (ValidationError, ValueError) as exc:
            st.error(str(exc))

def _render_audio_tab() -> None:
    st.subheader("Procesare Audio (Denoising Spectral & Cocktail Party)")
    st.info(
        "Separarea pe surse (Cocktail Party) din acest modul este orientativă, pe un singur canal via măști STFT. "
        "Sursele suprapuse pe aceleași frecvențe nu se separă complet fără mai multe microfoane / ICA / NMF."
    )
    uploaded = st.file_uploader("Încarcă fișier WAV (PCM)", type=["wav"], key="audio_upload")
    c1, c2, c3, c4 = st.columns(4)
    frame_size = c1.select_slider("Frame size", options=[128, 256, 512, 1024], value=256)
    hop_size = c2.select_slider("Hop size", options=[64, 128, 256, 512], value=128)
    noise_frames = c3.slider("Cadre profil zgomot", 1, 16, 4)
    reduction_factor = c4.slider("Factor atenuare", 0.0, 4.0, 1.5, step=0.1)

    if uploaded is not None:
        temp_path = _save_upload_to_temp(uploaded, ".wav")
        mode = st.radio("Operație", ["Denoising spectral", "Cocktail Party (separare orientativă)"], horizontal=True)
        if st.button("Procesează audio", key="btn_audio"):
            try:
                if mode == "Denoising spectral":
                    out_wav = temp_path.with_name(f"denoised_{temp_path.name}")
                    report = run_audio_denoise(
                        temp_path,
                        frame_size=frame_size,
                        hop_size=hop_size,
                        noise_frames=noise_frames,
                        reduction_factor=reduction_factor,
                        output_path=out_wav,
                    )
                    st.audio(temp_path.read_bytes(), format="audio/wav")
                    if report.output_path and report.output_path.exists():
                        cleaned_bytes = report.output_path.read_bytes()
                        st.audio(cleaned_bytes, format="audio/wav")
                        st.download_button(
                            "Descarcă WAV curățat",
                            data=cleaned_bytes,
                            file_name=report.output_path.name,
                            mime="audio/wav",
                        )
                else:
                    num_sources = st.slider("Număr surse", 2, 4, 2)
                    out_dir = temp_path.parent / f"sources_{temp_path.stem}"
                    paths = run_cocktail_party_separation(
                        temp_path,
                        num_sources=num_sources,
                        frame_size=frame_size,
                        hop_size=hop_size,
                        output_dir=out_dir,
                    )
                    for p in paths:  # type: ignore[union-attr]
                        st.audio(p.read_bytes(), format="audio/wav")
                        st.download_button(
                            f"Descarcă {p.name}",
                            data=p.read_bytes(),
                            file_name=p.name,
                            mime="audio/wav",
                        )
            except (ValidationError, ValueError) as exc:
                st.error(str(exc))

def main() -> None:
    st.title("FFT Signal & Image Processing Studio")
    st.caption("Arhitectură 3-tier: Domain (Cooley–Tukey de la zero) · Application (Services) · Infrastructure (I/O) · Presentation (Streamlit)")

    tabs = st.tabs([
        "FFT & Polinoame",
        "Convoluție 2D",
        "Epicicluri",
        "Compresie Imagini",
        "Audio",
    ])

    with tabs[0]:
        _render_fft_and_polynomials_tab()
    with tabs[1]:
        _render_conv2d_tab()
    with tabs[2]:
        _render_epicycles_tab()
    with tabs[3]:
        _render_image_compression_tab()
    with tabs[4]:
        _render_audio_tab()


if __name__ == "__main__":
    main()
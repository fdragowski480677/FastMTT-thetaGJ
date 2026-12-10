import argparse
import os
import sys
from pathlib import Path

import numpy as np

# Add source folder to path
fastmtt_path = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "source"))
if fastmtt_path not in sys.path:
    sys.path.insert(0, fastmtt_path)

from FastMTT_IO import (process_FastMTT, placeholder_vertex_covariances, stored_vertex_covariances,
                        has_sv_covariance_columns, SIGMA_ANGLE_WITH_SV_COV)

# decay_type of each leg per channel when not given in the input: 1 had, 2 electron, 3 muon
CHANNEL_DECAY_TYPES = {"tt": (1, 1), "mt": (3, 1), "et": (2, 1)}


def _first_existing(keys, preferred, fallbacks=()):
    for name in (preferred, *fallbacks):
        if name in keys:
            return name
    return None


def _resolution(pt_reco, pt_gen):
    pt_reco = np.asarray(pt_reco, dtype=np.float64)
    pt_gen = np.asarray(pt_gen, dtype=np.float64)
    mask = np.isfinite(pt_reco) & np.isfinite(pt_gen) & (pt_gen > 0)
    if not np.any(mask):
        return np.empty((0,), dtype=np.float64)
    return (pt_reco[mask] - pt_gen[mask]) / pt_gen[mask]


def plot_pt_resolution_hist(
    resolution,
    *,
    title,
    output_path,
    xmin=-1.0,
    xmax=1.0,
    bin_width=0.05,
):
    """Histogram of (pt_reco - pt_gen) / pt_gen."""

    try:
        import matplotlib.pyplot as plt
    except Exception as e:
        raise ImportError("Plotting requires matplotlib") from e

    res = np.asarray(resolution, dtype=np.float64)
    res = res[np.isfinite(res)]
    if res.size == 0:
        print(f"No points for histogram '{title}'; skipping.")
        return

    res = res[(res >= float(xmin)) & (res <= float(xmax))]
    if res.size == 0:
        print(f"No points in [{xmin}, {xmax}] for histogram '{title}'; skipping.")
        return

    mean = float(np.mean(res))
    std = float(np.std(res))
    n_points = int(res.size)

    bins = np.arange(float(xmin), float(xmax) + float(bin_width), float(bin_width))

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    plt.figure(figsize=(7, 6))
    ax = plt.gca()
    ax.hist(res, bins=bins, color="blue", alpha=0.75, edgecolor="black", density=True)
    plt.xlabel(r"$(p_T^{reco} - p_T^{gen}) / p_T^{gen}$")
    plt.ylabel("Density")
    plt.title(title)

    stats_text = "\n".join(
        [
            rf"$N = {n_points}$",
            rf"$\mu = {mean:.4f}$",
            rf"$\sigma = {std:.4f}$",
        ]
    )
    ax.text(
        0.97,
        0.97,
        stats_text,
        transform=ax.transAxes,
        ha="right",
        va="top",
        fontsize=10,
        bbox=dict(boxstyle="round", facecolor="white", edgecolor="black", alpha=0.85),
    )

    plt.grid(True, linestyle="--", alpha=0.4)
    plt.tight_layout()
    plt.savefig(out, dpi=200)
    plt.close()
    print(f"Saved plot: {out}")


def _load_parquet_inputs(file_path, entry_stop=None, channel="tt", pv_prefix="PVBS", gj_cov_scale=1.0,
                         sv_cov="auto"):
    try:
        import pandas as pd
    except Exception as e:
        raise ImportError(
            "Reading .parquet requires 'pandas' plus a parquet engine (recommended: 'pyarrow')."
        ) from e

    try:
        df = pd.read_parquet(file_path)
    except Exception as e:
        raise RuntimeError(
            f"Failed to read parquet file '{file_path}'. "
            "This typically requires 'pyarrow' (recommended) or 'fastparquet'."
        ) from e

    if entry_stop is not None:
        df = df.iloc[: int(entry_stop)]

    parsed = _parquet_df_to_fastmtt_inputs(df, channel=channel, pv_prefix=pv_prefix, gj_cov_scale=gj_cov_scale,
                                           sv_cov=sv_cov)
    parsed["_df"] = df
    return parsed


def vertex_covariance_source(columns, sv_cov="auto"):
    """'file' if the per-event SV covariance columns are used, else 'placeholder'.

    sv_cov: 'auto' (use the columns when present), 'file' (require them) or 'placeholder'.
    """
    present = has_sv_covariance_columns(columns)
    if sv_cov == "file" and not present:
        raise ValueError("--sv-cov file needs columns sv_cov<i><j>_1/2 in the input")
    if sv_cov not in ("auto", "file", "placeholder"):
        raise ValueError(f"Unknown sv_cov '{sv_cov}', expected auto, file or placeholder")
    return "file" if present and sv_cov != "placeholder" else "placeholder"


def _vertex_inputs(df, pv_prefix="PVBS", gj_cov_scale=1.0, sv_cov="auto"):
    """PV/SV inputs for the Gottfried-Jackson component, or None if the columns are missing.

    With per-event SV covariance columns (sv_cov<i><j>_<leg>) and sv_cov 'auto' or 'file', they are
    used together with a constant PV resolution (FastMTT_IO.stored_vertex_covariances). Otherwise
    the constant placeholder model is used. gj_cov_scale multiplies the standard deviations.
    """
    cols = set(df.columns)
    pv_cols = [f"{pv_prefix}_{c}" for c in "xyz"]
    sv_cols = [[f"sv_{c}_{leg}" for c in "xyz"] for leg in (1, 2)]
    if not all(c in cols for c in pv_cols + sv_cols[0] + sv_cols[1]):
        return None

    PV = df[pv_cols].to_numpy(dtype=np.float64)
    SV = np.stack([df[sv_cols[0]].to_numpy(dtype=np.float64), df[sv_cols[1]].to_numpy(dtype=np.float64)], axis=1)
    if "hasRefitSV_1" in cols and "hasRefitSV_2" in cols:
        hasSV = np.stack([df["hasRefitSV_1"].to_numpy(dtype=bool), df["hasRefitSV_2"].to_numpy(dtype=bool)], axis=1)
    else:
        hasSV = np.any(SV != 0, axis=-1)
    if vertex_covariance_source(cols, sv_cov) == "file":
        covPV, covSV = stored_vertex_covariances(df, SV, hasSV, scale=gj_cov_scale)
    else:
        covPV, covSV = placeholder_vertex_covariances(len(df), scale=gj_cov_scale)
    return {"PV": PV, "SV": SV, "covPV": covPV, "covSV": covSV, "hasSV": hasSV}


def _parquet_df_to_fastmtt_inputs(df, channel="tt", pv_prefix="PVBS", gj_cov_scale=1.0, sv_cov="auto"):
    cols = set(df.columns)

    b_pt1 = _first_existing(cols, "pt_1")
    b_eta1 = _first_existing(cols, "eta_1")
    b_phi1 = _first_existing(cols, "phi_1")
    b_m1 = _first_existing(cols, "mass_1", ("m_1",))

    b_pt2 = _first_existing(cols, "pt_2")
    b_eta2 = _first_existing(cols, "eta_2")
    b_phi2 = _first_existing(cols, "phi_2")
    b_m2 = _first_existing(cols, "mass_2", ("m_2",))

    b_met = _first_existing(cols, "met_pt", ("met",))
    b_metphi = _first_existing(cols, "met_phi", ("metphi",))

    b_covxx = _first_existing(cols, "met_covXX", ("metcov00",))
    b_covxy = _first_existing(cols, "met_covXY", ("metcov01",))
    b_covyy = _first_existing(cols, "met_covYY", ("metcov11",))

    b_dm1 = _first_existing(cols, "decayModePNet_1", ("decayMode_1", "dm_1", "dm1"))
    b_dm2 = _first_existing(cols, "decayModePNet_2", ("decayMode_2", "dm_2", "dm2"))

    b_type1 = _first_existing(cols, "decay_type_1", ("type_1", "type1"))
    b_type2 = _first_existing(cols, "decay_type_2", ("type_2", "type2"))

    required = [
        b_pt1,
        b_eta1,
        b_phi1,
        b_m1,
        b_pt2,
        b_eta2,
        b_phi2,
        b_m2,
        b_met,
        b_metphi,
        b_covxx,
        b_covxy,
        b_covyy,
    ]
    if any(x is None for x in required):
        raise ValueError(
            "Missing required columns for FastMTT input in parquet. "
            "Expected names like pt_*, eta_*, phi_*, mass_*/m_*, met_pt/met, met_phi/metphi, met_covXX/XY/YY."
        )

    pt1 = df[b_pt1].to_numpy(dtype=np.float64)
    eta1 = df[b_eta1].to_numpy(dtype=np.float64)
    phi1 = df[b_phi1].to_numpy(dtype=np.float64)
    m1 = df[b_m1].to_numpy(dtype=np.float64)

    pt2 = df[b_pt2].to_numpy(dtype=np.float64)
    eta2 = df[b_eta2].to_numpy(dtype=np.float64)
    phi2 = df[b_phi2].to_numpy(dtype=np.float64)
    m2 = df[b_m2].to_numpy(dtype=np.float64)

    met = df[b_met].to_numpy(dtype=np.float64)
    metphi = df[b_metphi].to_numpy(dtype=np.float64)

    covxx = df[b_covxx].to_numpy(dtype=np.float64)
    covxy = df[b_covxy].to_numpy(dtype=np.float64)
    covyy = df[b_covyy].to_numpy(dtype=np.float64)

    n = len(pt1)

    if b_type1 and b_type2:
        type1 = df[b_type1].to_numpy(dtype=np.int32)
        type2 = df[b_type2].to_numpy(dtype=np.int32)
    else:
        if channel not in CHANNEL_DECAY_TYPES:
            raise ValueError(f"Unsupported channel: {channel}")
        t1, t2 = CHANNEL_DECAY_TYPES[channel]
        type1 = np.full(n, t1, dtype=np.int32)
        type2 = np.full(n, t2, dtype=np.int32)

    dm1 = df[b_dm1].to_numpy(dtype=np.int32) if b_dm1 else np.full(n, -1, dtype=np.int32)
    dm2 = df[b_dm2].to_numpy(dtype=np.int32) if b_dm2 else np.full(n, -1, dtype=np.int32)

    dm1 = np.where(type1 == 1, dm1, -1).astype(np.int32)
    dm2 = np.where(type2 == 1, dm2, -1).astype(np.int32)

    measuredTauLeptons = np.stack(
        [
            np.stack([type1, pt1, eta1, phi1, m1, dm1], axis=1),
            np.stack([type2, pt2, eta2, phi2, m2, dm2], axis=1),
        ],
        axis=1,
    ).astype(np.float64)

    covMET = np.stack(
        [
            np.stack([covxx, covxy], axis=1),
            np.stack([covxy, covyy], axis=1),
        ],
        axis=1,
    ).astype(np.float64)

    metx = met * np.cos(metphi)
    mety = met * np.sin(metphi)

    return {
        "measuredTauLeptons": measuredTauLeptons,
        "measuredMETx": metx,
        "measuredMETy": mety,
        "covMET": covMET,
        "n": n,
        "vertex": _vertex_inputs(df, pv_prefix=pv_prefix, gj_cov_scale=gj_cov_scale, sv_cov=sv_cov),
    }


def _iter_parquet_batches(parquet_path, batch_rows=200_000, columns=None):
    """Yield pandas DataFrames from a single parquet file in row batches.

    This avoids loading the full dataset into memory.
    Requires pyarrow.
    """

    try:
        import pyarrow.parquet as pq
    except Exception as e:
        raise ImportError(
            "Streaming .parquet requires 'pyarrow'. Install it or set --chunk-rows 0 to load whole file."
        ) from e

    parquet_path = Path(parquet_path)
    if not parquet_path.is_file():
        raise ValueError(f"Expected a parquet file path, got: {parquet_path}")

    pf = pq.ParquetFile(parquet_path)
    for record_batch in pf.iter_batches(batch_size=int(batch_rows), columns=columns):
        yield record_batch.to_pandas()


def run_fastmtt_parquet(
    input_parquet,
    channel,
    batch_size,
    num_workers,
    entry_stop=None,
    chunk_rows=200_000,
    window=False,
    gj=False,
    pv_prefix="PVBS",
    gj_cov_scale=1.0,
    gj_options=None,
    output=None,
    plot_dir="images/fastMTT",
    sv_cov="auto",
    mass=None,
):
    output_parquet = Path(output) if output else Path.cwd() / "merged.parquet"
    output_parquet.parent.mkdir(parents=True, exist_ok=True)
    plot_dir = Path(plot_dir)

    def _run(parsed):
        vertex = parsed["vertex"] if gj else None
        if gj and vertex is None:
            raise ValueError(f"--gj needs columns {pv_prefix}_x/y/z and sv_x/y/z_1/2 in the input")
        return process_FastMTT(
            parsed["measuredTauLeptons"],
            parsed["measuredMETx"],
            parsed["measuredMETy"],
            parsed["covMET"],
            batch_size=batch_size,
            num_workers=num_workers,
            window=bool(window),
            vertex=vertex,
            gj=bool(gj),
            gj_options=gj_options,
            return_gj_used=True,
            mass=mass,
        )

    def _add_outputs(df, pt0, tau1pt0, tau2pt0, gj_used):
        df["FastMTT_pt"] = np.asarray(pt0, dtype=np.float32)
        df["FastMTT_pt_1"] = np.asarray(tau1pt0, dtype=np.float32)
        df["FastMTT_pt_2"] = np.asarray(tau2pt0, dtype=np.float32)
        if gj:
            df["FastMTT_GJ_used_1"] = gj_used[:, 0]
            df["FastMTT_GJ_used_2"] = gj_used[:, 1]
        return df

    # If chunk_rows <= 0, keep the old behaviour (load whole file)
    if chunk_rows is None or int(chunk_rows) <= 0:
        parsed = _load_parquet_inputs(str(input_parquet), entry_stop=entry_stop, channel=channel,
                                      pv_prefix=pv_prefix, gj_cov_scale=gj_cov_scale, sv_cov=sv_cov)

        measuredTauLeptons = parsed["measuredTauLeptons"]
        metx = parsed["measuredMETx"]
        mety = parsed["measuredMETy"]
        covMET = parsed["covMET"]

        print("Input shapes:", measuredTauLeptons.shape, covMET.shape, metx.shape, mety.shape)

        _m0, pt0, tau1pt0, tau2pt0, gj_used = _run(parsed)

        df = parsed.get("_df")
        if df is None:
            raise RuntimeError("Internal error: parquet dataframe not available")

        df = _add_outputs(df.copy(), pt0, tau1pt0, tau2pt0, gj_used)

        try:
            df.to_parquet(output_parquet, index=False)
        except Exception as e:
            raise RuntimeError(
                f"Failed to write parquet '{output_parquet}'. "
                "This typically requires 'pyarrow' (recommended) or 'fastparquet'."
            ) from e

        print(f"Wrote: {output_parquet}")

        # Required histograms: resolution using FastMTT leg pT vs genPart_pt
        missing_cols = [c for c in ("genPart_pt_1", "genPart_pt_2") if c not in df.columns]
        if missing_cols:
            print(f"Resolution plots skipped; missing columns: {missing_cols}")
        else:
            try:
                res1 = _resolution(pt_reco=tau1pt0, pt_gen=df["genPart_pt_1"].to_numpy())
                res2 = _resolution(pt_reco=tau2pt0, pt_gen=df["genPart_pt_2"].to_numpy())
                plot_pt_resolution_hist(
                    res1,
                    title="Resolution leg1: (FastMTT_pt_1 - genPart_pt_1) / genPart_pt_1",
                    output_path=plot_dir / "resolution_leg1.png",
                )
                plot_pt_resolution_hist(
                    res2,
                    title="Resolution leg2: (FastMTT_pt_2 - genPart_pt_2) / genPart_pt_2",
                    output_path=plot_dir / "resolution_leg2.png",
                )
            except Exception as e:
                print(f"Resolution plotting skipped (parquet): {e}")
        return

    # Streaming mode: read and write incrementally.
    try:
        import pyarrow as pa
        import pyarrow.parquet as pq
    except Exception as e:
        raise ImportError(
            "Streaming .parquet requires 'pyarrow'. Install it or set --chunk-rows 0."
        ) from e

    if output_parquet.exists():
        output_parquet.unlink()

    # For plotting without blowing memory: sample resolution values during streaming
    pf_in = pq.ParquetFile(Path(input_parquet))
    n_total_rows = pf_in.metadata.num_rows if pf_in.metadata is not None else None
    max_plot_points = 200_000
    if n_total_rows and n_total_rows > 0:
        p_keep = min(1.0, max_plot_points / float(n_total_rows))
    else:
        p_keep = 0.01

    sample_res1 = []
    sample_res2 = []

    writer = None
    processed_rows = 0

    for df_chunk in _iter_parquet_batches(input_parquet, batch_rows=int(chunk_rows)):
        if entry_stop is not None and processed_rows >= int(entry_stop):
            break

        if entry_stop is not None:
            remaining = int(entry_stop) - processed_rows
            if remaining <= 0:
                break
            if len(df_chunk) > remaining:
                df_chunk = df_chunk.iloc[:remaining]

        chunk_parsed = _parquet_df_to_fastmtt_inputs(df_chunk, channel=channel, pv_prefix=pv_prefix,
                                                     gj_cov_scale=gj_cov_scale, sv_cov=sv_cov)
        measuredTauLeptons = chunk_parsed["measuredTauLeptons"]
        metx = chunk_parsed["measuredMETx"]
        mety = chunk_parsed["measuredMETy"]
        covMET = chunk_parsed["covMET"]

        print("Chunk shapes:", measuredTauLeptons.shape, covMET.shape, metx.shape, mety.shape)

        _m0, pt0, tau1pt0, tau2pt0, gj_used = _run(chunk_parsed)

        df_out = _add_outputs(df_chunk.copy(), pt0, tau1pt0, tau2pt0, gj_used)

        # Sample required resolution values using FastMTT leg pT (tau1pt0/tau2pt0)
        try:
            if "genPart_pt_1" in df_chunk.columns:
                res1 = _resolution(pt_reco=tau1pt0, pt_gen=df_chunk["genPart_pt_1"].to_numpy())
                keep1 = np.random.random(res1.size) < p_keep
                if np.any(keep1):
                    sample_res1.append(res1[keep1])
            if "genPart_pt_2" in df_chunk.columns:
                res2 = _resolution(pt_reco=tau2pt0, pt_gen=df_chunk["genPart_pt_2"].to_numpy())
                keep2 = np.random.random(res2.size) < p_keep
                if np.any(keep2):
                    sample_res2.append(res2[keep2])
        except Exception:
            pass

        table = pa.Table.from_pandas(df_out, preserve_index=False)
        if writer is None:
            writer = pq.ParquetWriter(output_parquet, table.schema)
        writer.write_table(table)

        processed_rows += len(df_chunk)
        print(f"  wrote {processed_rows} rows -> {output_parquet}")

    if writer is not None:
        writer.close()

    print(f"Wrote: {output_parquet}")

    # Finalize resolution histograms from samples
    try:
        if sample_res1:
            res1 = np.concatenate(sample_res1, axis=0)
            if res1.size > max_plot_points:
                idx = np.random.choice(res1.size, size=max_plot_points, replace=False)
                res1 = res1[idx]
            plot_pt_resolution_hist(
                res1,
                title="Resolution leg1: (FastMTT_pt_1 - genPart_pt_1) / genPart_pt_1",
                output_path=plot_dir / "resolution_leg1.png",
            )
        else:
            print("Resolution leg1 skipped (streaming): missing genPart_pt_1 or no samples")

        if sample_res2:
            res2 = np.concatenate(sample_res2, axis=0)
            if res2.size > max_plot_points:
                idx = np.random.choice(res2.size, size=max_plot_points, replace=False)
                res2 = res2[idx]
            plot_pt_resolution_hist(
                res2,
                title="Resolution leg2: (FastMTT_pt_2 - genPart_pt_2) / genPart_pt_2",
                output_path=plot_dir / "resolution_leg2.png",
            )
        else:
            print("Resolution leg2 skipped (streaming): missing genPart_pt_2 or no samples")
    except Exception as e:
        print(f"Resolution plotting skipped (parquet streaming): {e}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("input", help="Input file (.parquet)")
    parser.add_argument("--channel", default="tt", choices=sorted(CHANNEL_DECAY_TYPES), help="Needed to infer leg types if not present")
    parser.add_argument("--batch-size", type=int, default=100)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument(
        "--entry-stop",
        type=int,
        default=None,
        help="Optional row stop for quick tests (parquet rows)",
    )
    parser.add_argument(
        "--chunk-rows",
        type=int,
        default=200_000,
        help="Parquet only: stream input in chunks of N rows (0 disables streaming)",
    )
    parser.add_argument(
        "--window",
        action="store_true",
        help="Enable FastMTT likelihood window components (enableLikelihoodComponents(window=True))",
    )
    parser.add_argument(
        "--gj",
        action="store_true",
        help="Enable the Gottfried-Jackson component from the PV->SV direction (needs PV and sv_* columns)",
    )
    parser.add_argument("--pv", default="PVBS", choices=["PVBS", "PV"],
                        help="Primary vertex columns for the GJ component (default: beamspot-constrained PVBS)")
    parser.add_argument("--gj-cov-scale", type=float, default=1.0,
                        help="Scale factor on the PV/SV resolution (standard deviations)")
    parser.add_argument("--sv-cov", default="auto", choices=["auto", "file", "placeholder"],
                        help="SV covariance: per-event sv_cov* columns when present (auto), required (file), "
                             "or the constant placeholder")
    parser.add_argument("--no-mass", action="store_true",
                        help="Disable the mass likelihood (recommended together with --window)")
    parser.add_argument("--kinematic-limit", action="store_true",
                        help="With --window, also exclude x < (m_vis/m_tau)^2 (always excluded without the window)")
    parser.add_argument("--estimator", default="max", choices=["max", "mean"],
                        help="Best x from the grid: largest likelihood (max) or likelihood-weighted mean of log x")
    parser.add_argument("--gj-sigma-angle", type=float, default=None,
                        help="Constant angular resolution in rad added to the GJ angle (default: 1.0e-3 with "
                             "per-event SV covariance, else Likelihood.gj_sigma_angle)")
    parser.add_argument("--gj-max-pull", type=float, default=None,
                        help="Drop legs whose measured GJ angle exceeds the physical maximum by more than this many sigma")
    parser.add_argument("--gj-model", default=None, choices=["rice", "gauss"],
                        help="GJ likelihood shape (default: Likelihood.gj_model)")
    parser.add_argument("--output", default=None, help="Output parquet (default: ./merged.parquet)")
    parser.add_argument("--plot-dir", default="images/fastMTT", help="Directory for resolution plots")
    args = parser.parse_args()

    file_path = Path(args.input)
    gj_options = {}
    if args.gj_sigma_angle is not None:
        gj_options["gj_sigma_angle"] = args.gj_sigma_angle
    elif args.gj and file_path.suffix.lower() == ".parquet":
        import pyarrow.parquet as pq
        if vertex_covariance_source(pq.ParquetFile(file_path).schema_arrow.names, args.sv_cov) == "file":
            gj_options["gj_sigma_angle"] = SIGMA_ANGLE_WITH_SV_COV
    if args.gj:
        source = "placeholder" if args.sv_cov == "placeholder" else "per-event SV covariance if present"
        print(f"GJ vertex covariance: {source}; options {gj_options}")
    if args.gj_max_pull is not None:
        gj_options["gj_max_pull"] = args.gj_max_pull
    if args.gj_model is not None:
        gj_options["gj_model"] = args.gj_model
    if args.kinematic_limit:
        gj_options["enforce_kinematic_limit"] = True
    if args.estimator != "max":
        gj_options["estimator"] = args.estimator

    if file_path.suffix.lower() != ".parquet":
        raise ValueError(f"Only .parquet input is supported now, got: {file_path}")

    run_fastmtt_parquet(
        input_parquet=file_path,
        channel=args.channel,
        batch_size=args.batch_size,
        num_workers=args.workers,
        entry_stop=args.entry_stop,
        chunk_rows=args.chunk_rows,
        window=args.window,
        gj=args.gj,
        pv_prefix=args.pv,
        gj_cov_scale=args.gj_cov_scale,
        gj_options=gj_options or None,
        output=args.output,
        plot_dir=args.plot_dir,
        sv_cov=args.sv_cov,
        mass=False if args.no_mass else None,
    )


if __name__ == "__main__":
    main()

import logging
import os
import time

import healpy as hp
import numpy as np
from smarties.hn import Spin_maps
from smarties.mapmaking import FrameworkSystematics

from smarties4planck.external_qp_planck import (
    get_angles,
    get_blms_fits,
)

logger = logging.getLogger(__name__)


def convert_alm_spin_to_plusminus(
    alm_pos_spin: np.ndarray, alm_neg_spin: np.ndarray, spin: int = 2
) -> tuple[np.ndarray, np.ndarray]:
    """
    Convert spin-weighted alms coefficients to the +/- basis.

    Parameters
    ----------
    alm_pos_spin: np.ndarray
        +spin coefficients.
    alm_neg_spin: np.ndarray
        -spin coefficients (same shape as ``alm_pos_spin``).
    spin: int (optional)
        Spin of the input coefficients (default 2).

    Returns
    -------
    tuple[np.ndarray, np.ndarray]
        ``(alm_plus, alm_minus)`` following Healpix convention
    """

    alm_plus = -1 * (alm_pos_spin + (-1) ** (spin) * alm_neg_spin) / (2)
    alm_minus = -1 * (alm_pos_spin - (-1) ** (spin) * alm_neg_spin) / (2j)
    return alm_plus, alm_minus

def rotate_alms(alms, rot_angle_rad, lmax, mmax):
    """Apply rotation to alm arrays."""
    alms = alms.copy()
    for m in range(0, mmax + 1, 2):
        if m == 0:
            continue
        f_rot = np.cos(m * rot_angle_rad) + 1j * np.sin(m * rot_angle_rad)
        idx_start = hp.Alm.getidx(lmax, m, m)
        idx_end = hp.Alm.getidx(lmax, lmax, m) + 1
        alms[:, idx_start:idx_end] *= f_rot
    return alms


# ----------------------------------------------------------------------
# Load Planck hit‑map moments and build spin maps
def _get_hit_mom_files(path_to_moments, det_name, detector_set):
    """Return the hit and moment FITS file paths of a single detector."""
    if detector_set in ["30A", "30B", "44A", "44B"]:
        # These frequencies could not be split by detector
        subset = detector_set[-1]
        hitfile = os.path.join(
            path_to_moments, f"polmoments_{det_name}_hits.{subset}.fits"
        )
        momfile = os.path.join(path_to_moments, f"polmoments_{det_name}.{subset}.fits")
    else:
        hitfile = os.path.join(path_to_moments, f"polmoments_{det_name}_hits.fits")
        momfile = os.path.join(path_to_moments, f"polmoments_{det_name}.fits")
    return hitfile, momfile


def _get_myangle(spin_ref, RIMO, det_name):
    """Rotation angle so that h-maps of the same detector pair follow the same convention as smarties."""
    if spin_ref == "Pxx":
        return -get_angles(RIMO, [det_name], ref="Dxx")[
            0
        ]  # rotation so that h-maps of the same det pair are the same
    return 0


def load_hits_planck_1_det(path_to_moments, det_name, detector_set, dtype=np.int32):
    """Load the Planck hit map of a single detector.

    """
    hitfile, _ = _get_hit_mom_files(path_to_moments, det_name, detector_set)
    return hp.read_map(hitfile, dtype=dtype)


def load_hmap_planck_1_det_masked(
    path_to_moments,
    det_name,
    detector_set,
    smax,
    myangle,
    hit,
    mask_hits,
    single_precision=True,
):
    """Load the Planck h-maps of one detector, restricted to the ``mask_hits`` pixels."""
    _, momfile = _get_hit_mom_files(path_to_moments, det_name, detector_set)

    real_dtype = np.float32 if single_precision else np.float64
    complex_dtype = np.complex64 if single_precision else np.complex128

    t1 = time.time()
    spins = hp.read_map(momfile, None, dtype=real_dtype)
    logger.info(f"Loaded spins in {time.time() - t1:.2f}s")

    hit_masked = hit[mask_hits]
    hitted_pixels = hit_masked > 0
    # Cast the hit normalisation to the real dtype so the division stays in the
    # requested precision (complex64 / int32 would otherwise promote to complex128).
    hit_float = hit_masked[hitted_pixels].astype(real_dtype)
    h_maps = np.zeros((smax + 1, hit_masked.shape[0]), dtype=complex_dtype)
    for s in range(1, smax + 1):
        buf = np.zeros(hit_masked.shape[0], dtype=complex_dtype)
        buf[hitted_pixels] = (
            spins[2 * s - 2][mask_hits][hitted_pixels]
            + 1j * spins[2 * s - 1][mask_hits][hitted_pixels]
        ) / hit_float
        if myangle != 0:
            buf *= np.cos(s * myangle) + 1j * np.sin(s * myangle)
        h_maps[s] = buf
    return h_maps


def build_Planck_h_maps_dictionnary(
    det_names,
    horns,
    moments_dir,
    detector_set,
    smax,
    spin_ref,
    RIMO,
    single_precision,
    detector_weights,
):
    """Load all detectors and build h_n_spin_dict up to a spin smax.

    Hits are read first to define the observed ``mask_hits`` pixels and the
    normalisation. The moments of each detector are then loaded and directly
    reduced to the masked h_n samples, so that no full-sky per-detector h-map
    is ever materialised.
    """
    t1 = time.time()
    hits = np.array(
        [
            load_hits_planck_1_det(moments_dir, det, detector_set, dtype=np.int32 if single_precision else np.int64)
            for det in det_names
        ]
    )
    logger.info(f"Loaded hits in {time.time() - t1:.2f}s")
    assert np.all(hits >= 0), "hit maps have negative values"

    weights = np.array([detector_weights[horn] for horn in horns], dtype=np.float32 if single_precision else np.float64)
    total_hits = np.einsum("d,dp->p", weights, hits)
    mask_hits = total_hits > 0

    list_hn_spins = np.arange(0, smax + 1)  # up to smax
    n_masked = int(np.sum(mask_hits))

    h_n_dict = {
        s: np.zeros(
            (len(det_names), n_masked),
            dtype=np.complex64 if single_precision else np.complex128,
        )
        for s in list_hn_spins
    }
    total_hits_masked = total_hits[mask_hits]

    for idet, det in enumerate(det_names):
        logger.info(f"Loading h-maps of detector {det}")
        hit = hits[idet]
        weighted_masked = (hit * weights[idet])[mask_hits]
        myangle = _get_myangle(spin_ref, RIMO, det)
        h_maps = load_hmap_planck_1_det_masked(
            moments_dir, det, detector_set, smax, myangle, hit, mask_hits, single_precision
        )
        h_n_dict[0][idet] = weighted_masked / total_hits_masked
        for s in list_hn_spins:
            if s == 0:
                continue
            h_n_dict[s][idet] = h_maps[s] * weighted_masked / total_hits_masked
    del h_maps


    assert np.all(h_n_dict[0].imag < 1e-7), "h_n_dict[0] has non-zero imaginary part"
    return Spin_maps.from_dictionary(h_n_dict), mask_hits


# ----------------------------------------------------------------------
# CMB generation
def generate_cmb_alms(
    det_names,
    seed_cmb,
    path_to_cl,
    polarized,
    nside,
    lmax,
    apply_pixel_window=False,
    single_precision=True,
):
    """Generate CMB alms from a Cl"""
    np.random.seed(seed_cmb)
    out_dtype = np.complex64 if single_precision else np.complex128
    cls = hp.read_cl(path_to_cl)
    if apply_pixel_window:
        match cls.shape:
            case (1,):
                cls *= hp.pixwin(nside, lmax=lmax, pol=False) ** 2
            case (3,):
                cls *= hp.pixwin(nside, lmax=lmax, pol=True) ** 2
    alms = hp.synalm(cls=cls, lmax=lmax, new=True)
    if alms.shape[0] == 1:
        logger.info("Alms only contain temperature, padding polarization with zeros")
        alms = np.atleast_2d(alms)
        alms = np.pad(alms, ((0, 2), (0, 0)), mode="constant", constant_values=0)
    if not polarized:
        alms[1] *= 0
        alms[2] *= 0

    alms=alms.astype(out_dtype, copy=False)
    alms_dict = {det: alms.copy() for det in det_names}

    return alms_dict


# ----------------------------------------------------------------------
# Map‑making with Smarties
def run_smarties_mapmaking(
    h_n_spin_dict,
    mask_hits,
    spin_sky_maps,
    spin_systematics_maps,
    lmax,
    pol_ang_rad,
    pol_efficiency,
    polarized_bolometers,
    inverse_mapmaking_matrix,
    return_inverse_mapmaking_matrix,
    single_precision,
    condition_number_mask,
    condition_number_threshold=10,


):
    """Compute final T, Q, U maps using FrameworkSystematics."""
    compute_polarization = np.sum(polarized_bolometers) >= 2
    if compute_polarization:
        syst = FrameworkSystematics(
            map_shape=(1, mask_hits.size), nstokes=3, lmax=lmax, list_spin_output=[0, -2, 2]
        )
    else:
        logger.info(f"Not enough polarized bolometersP: {np.sum(polarized_bolometers)}, only computing temperature map")
        syst = FrameworkSystematics(
            map_shape=(1, mask_hits.size), nstokes=1, lmax=lmax, list_spin_output=[0]
        )
    out = syst.compute_total_maps(
        mask=mask_hits,
        h_n_spin_dict=h_n_spin_dict,
        spin_sky_maps=spin_sky_maps,
        spin_systematics_maps=spin_systematics_maps,
        return_Q_U=False,
        inverse_mapmaking_matrix=inverse_mapmaking_matrix,
        return_inverse_mapmaking_matrix=return_inverse_mapmaking_matrix
        or condition_number_mask,
        polar_angle=pol_ang_rad,
        polar_efficiency_coeff=pol_efficiency,
        single_precision=single_precision,
    )
    if return_inverse_mapmaking_matrix or condition_number_mask:
        final_spin_maps, inverse_mapmaking_matrix = out
    else:
        final_spin_maps = out

    final_I = final_spin_maps[0].real
    if compute_polarization:
        final_Q = ((final_spin_maps[-2] + final_spin_maps[2]) / 2).real
        final_U = (1j * (final_spin_maps[-2] - final_spin_maps[2]) / 2).real

    tqu = np.zeros(
        (3 if compute_polarization else 1, mask_hits.size),
        dtype=np.float32 if single_precision else np.float64,
    )

    if condition_number_mask:
        cond_number = np.linalg.cond(inverse_mapmaking_matrix)
        cond_mask = cond_number < condition_number_threshold
        full_mask = cond_mask & mask_hits

        logger.info(f"Maximum value of the condition number: {np.max(cond_number)}")
    else:
        full_mask = mask_hits
    full_mask_hit_masked = full_mask[mask_hits]

    tqu[0, full_mask] = final_I[full_mask_hit_masked]
    if compute_polarization:
        tqu[1, full_mask] = final_Q[full_mask_hit_masked]
        tqu[2, full_mask] = final_U[full_mask_hit_masked]

    if return_inverse_mapmaking_matrix:
        return tqu, inverse_mapmaking_matrix
    else:
        return tqu


def get_Planck_det_blms(
    det_names,
    path_to_beams,
    lmax,
    mmax_beam,
    pol_ang_rad,
    blms_ref,
    polarisation_efficiencies,
    single_precision=True
):
    blms_dict = {}
    for idet, det in enumerate(det_names):
        polarisation_efficiency = polarisation_efficiencies[idet]
        beam_path = os.path.join(path_to_beams, f"blm_{det}.fits")
        blms = load_Planck_blms_copolar(
            beam_path,
            lmax=lmax,
            mmax=mmax_beam,
            isbalm=False,
            renorm=True,
            polang=pol_ang_rad[idet],
            blms_ref=blms_ref,
            poleff=polarisation_efficiency,
            single_precision=single_precision,
        )
        blms *= 1 / np.sqrt(4 * np.pi)  # renormalize to match smarties convention
        blms_dict[det] = blms.astype(np.complex64 if single_precision else np.complex128, copy=False)

    return blms_dict


def convert_Planck_blms_to_hp_format(blms, lmax, mmax, single_precision=True):
    blms_output = np.zeros(
        (3, hp.Alm.getsize(lmax, mmax)),
        dtype=np.complex64 if single_precision else np.complex128,
    )
    for l in range(lmax + 1):
        for m in range(min(l, mmax) + 1):
            idx_m = hp.Alm.getidx(lmax, l, m)
            blms_output[0, idx_m] = blms[l, m, 0]
            blms_output[1, idx_m] = blms[l, m, 1]
            blms_output[2, idx_m] = blms[l, m, 2]
    blms_output[1], blms_output[2] = convert_alm_spin_to_plusminus(
        blms_output[1].copy(), blms_output[2].copy(), spin=2
    )
    return blms_output


def load_Planck_blms_copolar(
    fitsfile,
    lmax,
    mmax,
    polang=0,
    blms_ref="Dxx",
    poleff=1,
    isbalm=False,
    renorm=True,
    single_precision=True,
):
    """Load the beam harmonic coefficients from a FITS file and convert them to the healpy format, if they do not contain polarization assumes copolarity."""
    blms_dtype = np.complex64 if single_precision else np.complex128
    blms_grasp = get_blms_fits(
        fitsfile, lmax=lmax, mmax=mmax, isbalm=isbalm, renorm=renorm
    )
    if blms_grasp.shape[2] == 1:
        logger.info(
            f"Blms in {fitsfile} do not contain polarization, assuming copolarity."
        )

        # Cast once so the whole copolarity computation stays in the requested
        # precision (get_blms_fits returns complex128).
        blms_grasp_temp = blms_grasp.astype(blms_dtype)
        blms_grasp = np.zeros(
            (3, hp.Alm.getsize(lmax, mmax)),
            dtype=blms_dtype,
        )

        def get_blm_lm(l: int, m: int):
            # Return b_lm
            if abs(m) > l or abs(m) > mmax:
                return 0.0j
            if m >= 0:
                return blms_grasp_temp[l, m, 0]
            else:
                mp = -m
                return ((-1) ** mp) * np.conjugate(blms_grasp_temp[l, mp, 0])

        phase_p2 = np.exp(2j * polang).astype(blms_dtype)
        phase_m2 = np.exp(-2j * polang).astype(blms_dtype)

        for l in range(lmax + 1):
            for m in range(min(l, mmax) + 1):
                idx_m = hp.Alm.getidx(lmax, l, m)
                blms_grasp[0, idx_m] = blms_grasp_temp[l, m, 0]

                b_m_plus_2 = phase_p2 * get_blm_lm(l, m + 2)
                b_m_minus_2 = phase_m2 * get_blm_lm(l, m - 2)

                blms_grasp[1, idx_m] = (
                    -0.5 * (b_m_plus_2 + b_m_minus_2) * poleff
                )  # blm E
                blms_grasp[2, idx_m] = (
                    0.5j * (b_m_plus_2 - b_m_minus_2) * poleff
                )  # blm B

    elif blms_grasp.shape[2] == 3:
        logger.info(f"Blms in {fitsfile} contains polarization.")
        blms_grasp = convert_Planck_blms_to_hp_format(
            blms_grasp, lmax, mmax, single_precision=single_precision
        )  # do not apply poleff to already polarized blms
        if blms_ref == "Pxx":
            # rotating the blms so that they are defined in Dxx
            blms_grasp = rotate_alms(blms_grasp, -polang, lmax, mmax)

    else:
        raise (ValueError)

    return blms_grasp

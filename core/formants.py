"""
Where the energy peaks are: formants, the thing people actually hear vowels by.

Why this exists (2026-10-30)
----------------------------
D7 fixed four descriptors - centroid, flatness, level, attack - after Burns
2019, which is work on the *timbre of non-linguistic sounds*.  It is a good
description of a door slamming.  It is the wrong description of a vowel:

    Peterson & Barney 1952 (JASA 24:175-184) measured 76 talkers and ten
    English vowels and showed that F1 and F2 alone place a vowel.

A centroid is a weighted average, so it collapses F1 and F2 into one number -
and two vowels whose formants sit differently can share a centroid.  That is
exactly the failure seen in the word experiment: four words, three units,
because two of them were ink with the same average colour.

So the spectrum is read the way the ear is said to: fit an all-pole model and
read its resonances off the poles.  This is not a phoneme recogniser; it is a
measurement of where the resonances are, which is what a vowel *is* under the
source-filter account (Fant 1960).
"""

import numpy as np

# # ASSUMPTION: the analysis rate, window length and search range.
#
# Formants are measured on a *short* window, not over a whole utterance: F1
# and F2 are properties of one vocal-tract shape, and averaging a second of
# speech smears every shape in it together.  40 ms is long enough for about
# two glottal cycles of a low male voice and short enough to stay inside one
# vowel.
#
# 8 kHz is the rate formant work usually uses: it leaves 4 kHz of bandwidth,
# well above F2 and below the range where a vocal tract has nothing to say.
# Decimating by cropping the spectrum (no aliasing) also keeps the LPC order
# at 2 + 8 = 10 poles instead of 46, which is the difference between fitting
# a vocal tract and fitting the noise.
ANALYSIS_RATE = 8000.0
WINDOW_MS = 40.0
LOW_HZ = 90.0
HIGH_HZ = 3600.0
# # ASSUMPTION: 400 Hz.  A formant is a sharp resonance; a pole wider than
# this is not a place the ear hears a peak at, and on a synthetic /i/ the
# true F2 pole sat at 550 Hz wide and was being thrown away while a
# harmonic at 830 Hz was kept instead.
MAX_BANDWIDTH_HZ = 400.0
# SOURCE: Peterson & Barney 1952 (JASA 24:175-184) measured adult male F1
#         between about 270 and 730 Hz; a woman's is roughly a fifth higher
#         and a child's can reach about 1100.  So a "first formant" above
#         1200 Hz is not a vocal tract, whatever produced it.
# # ASSUMPTION: the exact cut, 1200 Hz, sits above the highest measured
#               human F1 and below the film-score cluster (1693 Hz) that was
#               being filed as a vowel.
MAX_F1_HZ = 1200.0
# # ASSUMPTION: 0.97.  First-difference pre-emphasis, the usual value in
# formant work.  Without it the glottal source's own spectral tilt shows up
# as a pole near F0 (measured: a /i/ pitched at 120 Hz gave F1 = 188 Hz
# instead of 270, and its F2 was lost altogether).
PRE_EMPHASIS = 0.97


def _decimate(samples, rate, target):
    """
    Low-pass and resample by keeping the low end of the spectrum.

    Cropping `rfft` is an ideal brick-wall filter, so nothing above the new
    Nyquist folds back down into the formants - which is the whole reason not
    to just take every k-th sample.
    """
    data = np.asarray(samples, dtype=np.float64)
    if float(rate) == float(target):
        return data
    count = max(16, int(round(len(data) * float(target) / float(rate))))
    spectrum = np.fft.rfft(data)
    keep = max(2, min(len(spectrum), count // 2 + 1))
    return np.fft.irfft(spectrum[:keep], count)


def _loudest_window(data, rate):
    """The 40 ms of the sound with the most energy in it."""
    size = max(128, int(round(rate * WINDOW_MS / 1000.0)))
    if len(data) <= size:
        return data
    step = max(1, size // 2)
    best_start, best_energy = 0, -1.0
    for start in range(0, len(data) - size + 1, step):
        chunk = data[start:start + size]
        energy = float(np.dot(chunk, chunk))
        if energy > best_energy:
            best_start, best_energy = start, energy
    return data[best_start:best_start + size]


def _lpc(samples, order):
    """
    Linear prediction coefficients by the autocorrelation method.

    The classic estimator behind formant tracking: fit an all-pole model to
    the signal, then read its resonances off the poles.  Peak-picking on a
    smoothed spectrum was tried first and failed on a synthetic /u/ - the
    harmonic series makes too many peaks - which is why this is here.

    The autocorrelation is taken through the FFT: `np.correlate` is the
    direct sum, and on a second of audio at 44.1 kHz that is two billion
    multiplies per act of hearing (measured: 3 s per call, 130 s in one
    test).  The FFT gives the same first `order` lags in milliseconds.
    """
    data = np.asarray(samples, dtype=np.float64)
    data = data - data.mean()
    if not np.any(data):
        return None

    size = 1 << int(np.ceil(np.log2(max(len(data) * 2, 2))))
    spectrum = np.fft.rfft(data, size)
    correlation = np.fft.irfft(spectrum * np.conj(spectrum))[:order + 1]
    if correlation[0] <= 0:
        return None

    a = np.zeros(order + 1)
    a[0] = 1.0
    error = correlation[0]
    for i in range(1, order + 1):
        acc = correlation[i] + sum(a[j] * correlation[i - j]
                                   for j in range(1, i))
        k = -acc / error
        updated = a.copy()
        for j in range(1, i):
            updated[j] = a[j] + k * a[i - j]
        updated[i] = k
        a = updated
        error *= (1.0 - k * k)
        if error <= 0:
            break
    return a


def estimate(samples, rate, count=2):
    """
    The resonances of one stretch of sound, lowest first.

    Returns [(hz, bandwidth_hz), ...]; empty when there is nothing to
    measure.  Order follows the usual rule (2 + rate/1000), which is enough
    poles for a vocal tract and few enough not to fit the noise.
    """
    if samples is None or len(samples) < 128:
        return []

    data = _decimate(samples, rate, ANALYSIS_RATE)
    data = _loudest_window(data, ANALYSIS_RATE)
    # Pre-emphasis before the fit: flatten the source's spectral tilt so the
    # poles are the vocal tract's resonances and not the glottal pulse.
    data = np.append(data[:1], data[1:] - PRE_EMPHASIS * data[:-1])
    base_order = int(2 + ANALYSIS_RATE / 1000.0)

    def _found(coefficients, strict):
        out = []
        for root in np.roots(coefficients):
            if np.imag(root) <= 0:
                continue
            hz = abs(np.angle(root)) * ANALYSIS_RATE / (2.0 * np.pi)
            bandwidth = -np.log(max(abs(root), 1e-9)) * ANALYSIS_RATE / np.pi
            if strict:
                ok = (LOW_HZ <= hz <= HIGH_HZ
                      and bandwidth < MAX_BANDWIDTH_HZ)
            else:
                ok = (LOW_HZ <= hz <= HIGH_HZ
                      and MAX_BANDWIDTH_HZ <= bandwidth < 700.0)
            if ok:
                out.append((hz, bandwidth))
        return out

    coefficients = _lpc(data, base_order)
    if coefficients is None:
        return []
    found = _found(coefficients, True)
    if len(found) < count:
        # Very low formants can lose their lowest narrow pole under quiet
        # room noise; a slightly higher-order fit recovers it before the
        # looser-bandwidth fallback is used.
        extra = _lpc(data, base_order + 4)
        extra_found = _found(extra, True) if extra is not None else []
        recovered_low = (
            len(extra_found) >= count
            and (not found
                 or min(item[0] for item in extra_found)
                 < 0.75 * found[0][0]))
        if recovered_low:
            found = extra_found
        else:
            # The strict bandwidth is what keeps a harmonic from being taken
            # for a formant, but on a real rendered voice it sometimes leaves
            # only one pole - measured on Miku V4: six of thirty-four windows.
            # A second look with a looser limit is better than reporting a
            # vowel with no F2 at all; the alternative was F1 copied into F2,
            # which opened a category of its own.
            found.extend(_found(coefficients, False))

    found.sort(key=lambda item: item[0])
    return [(round(hz, 1), round(bandwidth, 1))
            for hz, bandwidth in found[:count]]


def normalised(samples, rate, high_hz=None):
    """
    F1 and F2 as fractions of the ERB-rate scale, 0..1.

    Not hertz and not hertz/max: the ear resolves frequencies on a
    compressive scale, and the ERB-rate (Glasberg & Moore 1990) is the one
    this project already uses for its cochlear bands.  On that scale two
    vowels that sound a step apart are a step apart at any pitch, which a
    linear ratio does not give.

    Missing formants are filled by carrying the last one down, so the vector
    never changes length and two sounds can always be compared.
    """
    found = estimate(samples, rate, count=2)
    values = [erb_fraction(hz, high_hz or HIGH_HZ) for hz, _ in found]
    # A missing formant is 0.0, not a copy of the one that was found.  The
    # copy made F1 and F2 identical, and on a real rendered voice that
    # opened a category of its own: two windows with one pole each became
    # "unit 1, F1 510, F2 510" and sat in the vocabulary as if it were a
    # vowel.  Zero says "no second resonance here", which is true, and is
    # below every vowel's F2 so it cannot be mistaken for one.
    while len(values) < 2:
        values.append(0.0)
    return values[:2]


def erb_rate(hz):
    """ERB-rate in ERB units: 21.4 * log10(1 + 0.00437 * hz)."""
    return 21.4 * np.log10(1.0 + 0.00437 * max(float(hz), 1.0))


def erb_fraction(hz, high_hz=None):
    """Where `hz` sits on the ERB scale, as 0..1 up to `high_hz`."""
    return float(erb_rate(hz) / erb_rate(high_hz or HIGH_HZ))


def hz_from_fraction(fraction):
    """The inverse of `erb_fraction`, clamped to the analysis range."""
    top = float(erb_rate(HIGH_HZ))
    value = max(0.0, min(1.0, float(fraction))) * top
    return (10.0 ** (value / 21.4) - 1.0) / 0.00437


def resonator(samples, rate, hz, bandwidth_hz=90.0):
    """
    A two-pole resonator - the smallest thing that makes a formant.

    Used to *produce* a vowel as well as to check one: a glottal pulse train
    through two of these is the source-filter model (Fant 1960).
    """
    data = np.asarray(samples, dtype=np.float64)
    r = np.exp(-np.pi * bandwidth_hz / rate)
    theta = 2.0 * np.pi * hz / rate
    a1 = 2.0 * r * np.cos(theta)
    a2 = -r * r
    out = np.zeros_like(data)
    for n in range(len(data)):
        previous = out[n - 1] if n >= 1 else 0.0
        before = out[n - 2] if n >= 2 else 0.0
        out[n] = data[n] + a1 * previous + a2 * before
    return out


def glide_resonator(samples, rate, start_hz, end_hz,
                    bandwidth_hz=90.0, transition_samples=0):
    """
    The same two-pole resonator, with its centre moving to the target.

    The first `transition_samples` interpolate linearly from `start_hz` to
    `end_hz`; afterwards it is the ordinary fixed resonator.  This is the
    production-side formant transition (Dorman et al. 1977), not a changing
    perception parameter.
    """
    data = np.asarray(samples, dtype=np.float64)
    out = np.zeros_like(data)
    count = int(max(0, min(len(data), transition_samples)))
    if count <= 0 or abs(float(start_hz) - float(end_hz)) < 1e-9:
        return resonator(data, rate, end_hz, bandwidth_hz)
    r = np.exp(-np.pi * bandwidth_hz / rate)
    previous = before = 0.0
    for n in range(len(data)):
        if n < count:
            fraction = n / float(count)
            hz = float(start_hz) + (float(end_hz) - float(start_hz)) * fraction
        else:
            hz = float(end_hz)
        theta = 2.0 * np.pi * hz / rate
        a1 = 2.0 * r * np.cos(theta)
        a2 = -r * r
        value = data[n] + a1 * previous + a2 * before
        out[n] = value
        before, previous = previous, value
    return out

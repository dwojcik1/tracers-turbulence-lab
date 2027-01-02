"""
The quiet levels of the instruments, drawn under their spectra.
"""

# Level of one component in quiet intervals, per sqrt(Hz): pT for MAG and MSC, µV/m for EFI. Measured for this app in
# the public data of TRACERS 2: the 5th percentile of short spectra from December 2025 to August 2026 (MAG: two days,
# MSC: three 6 h intervals, EFI: two), times 2 for the scatter of a spectrum averaged over three windows. It agrees
# within about 20 % between the dates.
NOISE = {
    'MAG': [((0.5, 115.0), (1.0, 65.0), (2.0, 54.0), (3.0, 44.0), (5.0, 38.0), (8.0, 34.0))],
    'MSC': [((4.0, 17.5), (8.0, 2.7), (16.0, 1.4), (20.0, 1.25), (30.0, 0.9), (40.0, 0.65), (80.0, 0.36), (150.0, 0.23),
            (300.0, 0.14), (500.0, 0.11), (700.0, 0.11), (900.0, 0.13), (1000.0, 0.15))],
    'EFI': [((8.0, 22.0), (16.0, 5.3), (20.0, 3.3), (30.0, 2.4), (40.0, 1.8), (80.0, 1.1), (150.0, 1.05), (300.0, 0.9),
            (500.0, 0.9), (700.0, 1.0), (1000.0, 1.2))]}

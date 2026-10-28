"""Agent-guided peptide design on the MAC-AMP structure (no RL).

Version 1: de novo design with a VAE.
Version 2: seed-guided design with ESM2 log-odds.
pMIC convention (project record): negative log of MIC, HIGHER = MORE POTENT.
"""

AA = "ACDEFGHIKLMNPQRSTVWY"

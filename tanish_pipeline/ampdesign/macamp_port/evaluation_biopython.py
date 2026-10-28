# Ported from MAC-AMP (https://github.com/CLMFAP/MAC-AMP_v1, MIT licence, see LICENSE_MAC-AMP.txt in this folder).
# Source: Generation_Module/evaluation_biopython.py: biopython_protein_analysis.
# Changes:
#   - Chinese comments and error strings translated to English.
#   - amino_acids_percent: upstream calls params.get_amino_acids_percent(), which Biopython 1.88 no longer has. With the upstream call every
#     peptide would come back as an error record. The replacement is the property `amino_acids_percent`, which in Biopython 1.88 returns
#     PERCENTAGES (0-100; 'GG' gives G = 100.0) where the old method returned fractions (0-1), so it is divided by 100 to give upstream's
#     numbers. This is the only behaviour change.
#   - The debug loop that called every ProtParam method and only print()ed the values was removed (it fed nothing into the result;
#     print is replaced by nothing). The returned JSON is the same.
import json
import logging
from typing import List
import ast

# 1. Biopython ProteinAnalysis
from Bio.SeqUtils import ProtParam

logger = logging.getLogger(__name__)


def _amino_acids_percent(params):
    if hasattr(params, "get_amino_acids_percent"):      # older Biopython (what upstream was written against)
        return params.get_amino_acids_percent()
    return {aa: v / 100.0 for aa, v in params.amino_acids_percent.items()}      # Biopython >= 1.80: property, in percent


def biopython_protein_analysis(seqs: List[str]) -> str:
    """
    Analyse several protein sequences with Biopython's ProteinAnalysis.
    """
    if isinstance(seqs, str):
        try:
            seqs = ast.literal_eval(seqs)
        except (ValueError, SyntaxError):
            return [{'error': f"cannot parse the string argument as a list: {seqs}"}]

    logger.debug("Function: biopython_protein_analysis, Input: %s", seqs)
    results = []
    for seq in seqs:
        try:
            params = ProtParam.ProteinAnalysis(seq)
            result = {
                'sequence': seq,
                'molecular_weight': params.molecular_weight(),
                'aromaticity': params.aromaticity(),
                'instability_index': params.instability_index(),
                'flexibility': params.flexibility(),
                'isoelectric_point': params.isoelectric_point(),
                'gravy': params.gravy(),
                'charge_at_pH_7.4': params.charge_at_pH(7.4),
                'secondary_structure_fraction': params.secondary_structure_fraction(),
                'amino_acids_percent': _amino_acids_percent(params),
            }
            results.append(result)
        except Exception as e:
            results.append({'sequence': seq, 'error': str(e)})
    return json.dumps({"biopython_protein_analysis": results})

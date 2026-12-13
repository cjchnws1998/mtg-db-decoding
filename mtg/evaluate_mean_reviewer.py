"""Official and R18 comparisons for fixed T-mean gating."""

from mtg.reviewer_supplement import (
    OFFICIAL,NAMES,Prepared,PRH,COUNTS,accuracy,decode,gate,inspect,official_boxes,
    official_model,pairs,prepare_eval_tensor,read_detection_image,read_reference,
    get_model,settings,sha,write_csv,json_write,seed_all,RESULTS,
)

OUT=RESULTS/"reviewer_mean_gate"

MEAN_CUT=.3911

MAX_CUT=.4263

#!/usr/bin/env bash
set -euo pipefail

GMX="${GMX:-gmx}"
CENTER_GROUP="${CENTER_GROUP:-1}"
OUTPUT_GROUP="${OUTPUT_GROUP:-0}"

mkdir -p /mnt/d/cypx/paper/figure6D_representative_rare_states_fullmouth/structures

# The generated commands use Protein (commonly group 1) for centering and System (commonly group 0) for output.
# Override when needed, for example: CENTER_GROUP=1 OUTPUT_GROUP=0 bash /mnt/d/cypx/paper/figure6D_representative_rare_states_fullmouth/extract_figure6D_representative_frames.sh

echo "Extracting MSM–RMSD-specific"
printf "%s\n%s\n" "$CENTER_GROUP" "$OUTPUT_GROUP" | "$GMX" trjconv -s /mnt/d/cypx/test1/c08_0p2us.tpr -f /mnt/d/cypx/test1/c08_0p2us.xtc -o /mnt/d/cypx/paper/figure6D_representative_rare_states_fullmouth/structures/MSM_RMSD_specific.pdb -dump 176500.000000 -pbc mol -center

echo "Extracting AL+RL-specific"
printf "%s\n%s\n" "$CENTER_GROUP" "$OUTPUT_GROUP" | "$GMX" trjconv -s /mnt/d/cypx/test2_AL_RL_rep2/c15_0p2us.tpr -f /mnt/d/cypx/test2_AL_RL_rep2/c15_0p2us.xtc -o /mnt/d/cypx/paper/figure6D_representative_rare_states_fullmouth/structures/AL_RL_specific.pdb -dump 94100.000000 -pbc mol -center

echo "Extracting Deep-Adaptive-specific"
printf "%s\n%s\n" "$CENTER_GROUP" "$OUTPUT_GROUP" | "$GMX" trjconv -s /mnt/d/cypx/test3_Deep_Adaptive_2/c03_0p2us.tpr -f /mnt/d/cypx/test3_Deep_Adaptive_2/c03_0p2us.xtc -o /mnt/d/cypx/paper/figure6D_representative_rare_states_fullmouth/structures/Deep_Adaptive_specific.pdb -dump 176800.000000 -pbc mol -center

echo "Extracting Shared by all three"
printf "%s\n%s\n" "$CENTER_GROUP" "$OUTPUT_GROUP" | "$GMX" trjconv -s /mnt/d/cypx/test3_Deep_Adaptive_2/c20_0p2us.tpr -f /mnt/d/cypx/test3_Deep_Adaptive_2/c20_0p2us.xtc -o /mnt/d/cypx/paper/figure6D_representative_rare_states_fullmouth/structures/All_three_shared.pdb -dump 26000.000000 -pbc mol -center

echo "Figure 6D representative-frame extraction completed."

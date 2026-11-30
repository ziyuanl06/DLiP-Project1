#!/bin/bash

year=${1:-2026}
start_month=${2:-10}
end_month=${3:-$start_month}
raw_dir=${4:-data/game_zips}
max_games=${5:-100}
out_dir=${6:-data/processed_games}

# From month 8 to 8 inclusive
for month in $(seq "$start_month" "$end_month"); do
    # Format the month with a leading zero
    formatted_month=$(printf "%02d" $month)

    file_path="${raw_dir}/lichess_db_standard_rated_${year}-${formatted_month}.pgn.zst"
    echo "Processing file: $file_path"
    zstdcat "$file_path" | python src/format_data.py "$year" "$formatted_month" "$max_games" "$out_dir"
    if [ $? -eq 0 ]; then
        echo "Successfully processed $file_path"
    else
        echo "Failed to process $file_path" >&2
    fi
done

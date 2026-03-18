#!/bin/bash

# Exit on error
set -e

# Function to download a file using aria2c or fallback to wget/curl
download_file() {
    url=$1
    filename=$2
    echo "Downloading $url as $filename..."
    
    if command -v aria2c &> /dev/null; then
        aria2c -x 16 -s 64 -j 8 -d ./tmp_download -o "$filename" "$url"
    elif command -v wget &> /dev/null; then
        wget -O "./tmp_download/$filename" "$url"
    elif command -v curl &> /dev/null; then
        curl -L -o "./tmp_download/$filename" "$url"
    else
        echo "Error: Neither aria2c, wget, nor curl is available. Please install one of them."
        exit 1
    fi
}

# Function to extract a tgz file and sync its contents
extract_and_sync() {
    tar_file=$1
    folder_name=$2
    echo "Extracting $tar_file..."
    tar -xzf "$tar_file" -C ./tmp_download
    rm "$tar_file"

    echo "Syncing files from $folder_name to trainval_sensor_blobs/trainval..."
    rsync -rv "./tmp_download/$folder_name/" ./trainval_sensor_blobs/trainval

    echo "Cleaning up $folder_name..."
    rm -rf "./tmp_download/$folder_name"
}

# Process both current and history split for a given index
process_split() {
    split=$1

    file_name_current="navtrain_current_${split}.tgz"
    file_name_history="navtrain_history_${split}.tgz"

    # Download and extract current split
    download_file "https://s3.eu-central-1.amazonaws.com/avg-projects-2/navsim/navtrain_current_${split}.tgz" "$file_name_current"
    extract_and_sync "./tmp_download/$file_name_current" "current_split_${split}"

    # Download and extract history split
    download_file "https://s3.eu-central-1.amazonaws.com/avg-projects-2/navsim/navtrain_history_${split}.tgz" "$file_name_history"
    extract_and_sync "./tmp_download/$file_name_history" "history_split_${split}"
}

# Download and extract the OpenScene dataset metadata
download_file "https://huggingface.co/datasets/OpenDriveLab/OpenScene/resolve/main/openscene-v1.1/openscene_metadata_trainval.tgz" "openscene_metadata_trainval.tgz"
# echo "Extracting OpenScene metadata..."
# tar -xzf "./tmp_download/openscene_metadata_trainval.tgz" -C ./tmp_download
# rm "./tmp_download/openscene_metadata_trainval.tgz"
# mv ./tmp_download/openscene-v1.1/meta_datas trainval_navsim_logs
# rm -rf ./tmp_download/openscene-v1.1

# Create target directory for extracted sensor blobs
# mkdir -p trainval_sensor_blobs/trainval

# Download, extract, and sync all splits (change {1..4} to appropriate range if needed)
for split in {1..4}; do
    process_split "$split"
done

echo "All downloads and extractions are complete."
#!/bin/bash
# bash tests/test_parquet.sh

test_version="test_parquet"

# Abort on errors
set -e
trap 'echo "An error occurred. Exiting..."; exit 1' ERR

if [ -z "$LXUSERNAME" ]; then
    echo "LXUSERNAME is not set. Please set it in your environment or export manually."
    exit 1
fi
if [ -z "$TESTDIRECTORY" ]; then
    echo "TESTDIRECTORY is not set. Please set it in your environment or export manually."
    exit 1
fi

# Ensure data directory exists
mkdir -p "$TESTDIRECTORY/data/parquet"
DEST_FILE="$TESTDIRECTORY/data/parquet/columns_0.parquet"

# Copy or download the file
if [ ! -f $DEST_FILE ]; then
    echo "Copying test file to: $DEST_FILE"
    # Define the source file path
    SOURCE_FILE=/eos/cms/store/group/phys_btag/b-hive/test_files/data/parquet/columns_0.parquet
    if [ -f "$SOURCE_FILE" ]; then
        echo "File exists locally."
        cp $SOURCE_FILE $DEST_FILE
    else
        echo "File not found locally. Attempting remote download..."
        scp -r $LXUSERNAME@lxplus.cern.ch:$SOURCE_FILE $DEST_FILE
        if [ $? -eq 0 ]; then
            echo "File downloaded successfully."
        else
            echo "Failed to download the file. Aborting."
            exit 1
        fi
    fi
fi

# Create filelist
FILELIST="$TESTDIRECTORY/data/parquet/filelist.txt"
echo "$DEST_FILE" > "$FILELIST"

echo "Deleting old parquet tests."
for task in DatasetConstructorTask TrainingTask InferenceTask ROCCurveTask; do
    for config in ttcc; do
        path="$DATA_PATH/$task/$config/debug/$test_version"
        if [ -d "$path" ]; then
            rm -r "$path"
        fi
    done
done

echo "Begining testing..."

printf "\n+++++++++++++++++++++++++++++++++++++++++++++++++++++\n"
printf "+      DatasetConstructorTask test with Parquet     +\n"
printf "+++++++++++++++++++++++++++++++++++++++++++++++++++++\n\n"

time law run DatasetConstructorTask \
        --debug True \
		--config ttcc \
		--dataset-version $test_version \
		--filelist $FILELIST \
		--coffea-worker 10

printf "\n++++++++++++++++++++++\n"
printf "+     SUCCESS :D     +\n"
printf "++++++++++++++++++++++\n\n"

#!/bin/bash
# Builds the standalone program for each system into dist/: one self-contained file per system (no .NET needed to
# run it), packed with the README and licences. Only the Linux build can be run on this machine.
set -euo pipefail
cd "$(dirname "$0")"

SYSTEMS=(win-x64 linux-x64 osx-arm64 osx-x64)
VERSION="$(sed -n 's:.*<Version>\(.*\)</Version>.*:\1:p' LipsyncBuilder.csproj)"

rm -rf dist
for system in "${SYSTEMS[@]}"; do
    folder="dist/lipsync-builder-$VERSION-$system"
    dotnet publish LipsyncBuilder.csproj -c Release -r "$system" --self-contained true -nologo -v q \
        -p:PublishSingleFile=true -p:PublishTrimmed=true -p:EnableCompressionInSingleFile=true \
        -p:DebugType=none -o "$folder"
    cp README.txt LICENSES.txt "$folder/"
    if [[ "$system" == win-* ]]; then
        (cd dist && zip -q -r "$(basename "$folder").zip" "$(basename "$folder")")
    else
        tar -C dist -czf "$folder.tar.gz" "$(basename "$folder")"
    fi
done
ls -la dist

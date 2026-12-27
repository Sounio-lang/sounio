#!/bin/bash
#SBATCH --job-name=sato-g0low-vc-real
#SBATCH --partition=cpu-hpc
#SBATCH --qos=normal
#SBATCH --exclude=dl380p-dl380p-proxmox,gpuorangefs-5860-proxmox
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=04:00:00
#SBATCH --chdir=/tmp
#SBATCH --output=/orangefs/training/claude/tribe-music/a3-g0low/real/job-%j.log
# [Sato] A3 low-signal gate, decision 4: J and K on the real data, once, both programs. L-P5 held (6/6 and 18/18).
# Exploratory. The variance diagnostic (Slurm 43347) was seen first, so what follows is a consistency check, not a prediction:
# its shares imply K1..K4 of about 0.6 to 0.8, with S3 lowest. Run: under 60 min, under 16 GiB, 24 rows each, agreement 1e-9.
set -euo pipefail
BASE=/orangefs/training/claude/tribe-music; G=$BASE/a3-g0low
SIO=aa8c4cafefbefceea893a8b7287516830d5facb3; CPP=415ff752fa9c9ac2518dc036e98c292089a46d1e
W=/tmp/sato-vc-real-$SLURM_JOB_ID; mkdir -p "$W/home"; trap 'rm -rf "$W"' EXIT; export HOME=$W/home
test ! -e "$G/real/sio.tsv"; test ! -e "$G/real/cpp.tsv"
echo "node $(hostname) start $(date -Is)"
echo "808ab41ba7d03f804c6d57c9a5839ec3fbbe225fc10674cfb8cff25dcadc4e59  $G/sio/results.tsv" | sha256sum -c
echo "74a14672d70a62efd0db298b9721b74917fb2762bf0c57a07b8f6b15489887c3  $G/cpp/results.tsv" | sha256sum -c
cp "$G/cpp/bin/g0low-$CPP" "$W/cpp"; chmod +x "$W/cpp"
echo "65ae15593c8ab482f1cc64610fe932f950f2c377dc4f85bc0c7f4c7b8f8d8c4b  $W/cpp" | sha256sum -c
cmpvc() { awk -F '\t' 'NR==FNR{a[$1]=$2;n++;next} {m++; if(!($1 in a)){bad++;next} if($1=="quantity")next; if($2=="NA"||a[$1]=="NA"){if($2!=a[$1])bad++;next} d=$2-a[$1]; if(d<0)d=-d; if(d>x)x=d; if(d>1e-9)bad++} END{printf "rows %d %d max_abs_diff %.3g bad %d\n",n,m,x,bad; exit !(n==25&&m==25&&bad==0)}' "$1" "$2"; }
cmpvc "$G/sio/vc-synthetic.tsv" "$G/cpp/vc-synthetic.tsv"; echo "SYNTHETIC AGREE"
git init -q "$W/r"; cd "$W/r"
git fetch -q --depth=1 https://github.com/Sounio-lang/sounio.git "$SIO"; git checkout -q --detach FETCH_HEAD
test "$(git rev-parse HEAD)" = "$SIO"
export SOUNIO_SOUC_ENGINE=madaros; ulimit -s unlimited
./bin/souc build experiments/tribe_music_a3/g0low.sio -o "$W/sio" > "$W/build.log" 2>&1 || { tail -40 "$W/build.log"; exit 1; }
"$W/cpp" vc "$BASE" "$W/cpp.tsv"; echo "cpp done $(date -Is)"
"$W/sio" vc "$BASE" "$W/sio.tsv"; echo "sio done $(date -Is)"
cp "$W/sio.tsv" "$G/real/sio.tsv"; cp "$W/cpp.tsv" "$G/real/cpp.tsv"; sha256sum "$G"/real/*.tsv
cmpvc "$G/real/sio.tsv" "$G/real/cpp.tsv" && echo "REAL AGREE"
echo "end $(date -Is)"

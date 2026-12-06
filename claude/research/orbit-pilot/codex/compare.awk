# -v kind=table|corpus; first file = reference, second = observation.
# Stable identity for duplicate names is occurrence in original IR order.
BEGIN { OFS="\t" }
FNR==1 { delete copies; ++side }
kind=="table" {
    copies[$1]++; key=$1 SUBSEP copies[$1]; label[key]=$1 OFS copies[$1]
    if (side==1) left[key]=$3 " " $4; else right[key]=$3 " " $4
    next
}
kind=="corpus" {
    key=$1; label[key]=$1
    if (side==1) {left[key]=$0; ls[key]=$2} else {right[key]=$0; rs[key]=$2}
    next
}
END {
    for (key in label) {
        if (!(key in left) || !(key in right)) print label[key],"membership-change"
        else if (kind=="corpus" && (ls[key]=="censored" || rs[key]=="censored")) print label[key],"censored"
        else if (left[key]!=right[key]) print label[key],"changed"
    }
}

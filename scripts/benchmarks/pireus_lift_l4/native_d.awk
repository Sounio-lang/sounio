# Each direction contains one million updates. Use the median of paired
# durations for a round trip, including both directions in the numerator.
function median(key, col,    i,j,v,a) {
    for (i=1; i<=21; i++) {
        v = times[key,col,i]
        j=i
        while (j>1 && a[j-1]>v) { a[j]=a[j-1]; j-- }
        a[j]=v
    }
    return a[11]
}
/^(NORMAL|STRESS)$/ {panel=$1}
/^PASS / {checks++}
/^NS / {
    if (NF!=7 || $4<=0 || $5<=0 || $6<=0 || $7<=0) bad=1
    key=panel " " $2 " " ($3 ? "Q18+fallback" : "Q20")
    i=++count[key]
    for (c=4; c<=7; c++) times[key,c,i]=$c+0
    times[key,8,i]=$4+$5
    times[key,9,i]=$6+$7
}
/^NATIVE_D_PASS$/ {ok=1}
END {
    if (!ok || bad || checks!=14 || length(count)!=8) exit 1
    print "panel chains mode GPU_fwd GPU_rev GPU_pair host_fwd host_rev host_pair (Msteps/s)"
    for (key in count) {
        if (count[key]!=21) exit 1
        printf "%s %.3f %.3f %.3f %.3f %.3f %.3f\n", key, 1e9/median(key,4), 1e9/median(key,5), 2e9/median(key,8), 1e9/median(key,6), 1e9/median(key,7), 2e9/median(key,9)
    }
}

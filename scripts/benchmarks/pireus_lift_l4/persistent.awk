function med(key, col,   i,j,v,a) {
    for (i=2; i<23; i++) {
        v=ns[key,col,i]
        j=i
        while (j>2 && a[j-1]>v) { a[j]=a[j-1]; j-- }
        a[j]=v
    }
    return a[12]
}
BEGIN {
    if (csv) print "panel,chains,precision,method,rep,event_ns,host_ns,submit_ns,graph_setup_ns" >csv
}
/^CASE / {
    if (($2!=0 && $2!=1) || ($3!=250 && $3!=4000) || ($4!=0 && $4!=1)) bad=1
    panel=$2?"stress":"normal"
    n=$3
    mode=single?single:$4?"Q18":"Q20"
    k=panel " " n " " mode
    if (cases[k]++) bad=1
}
/^GRAPH_NS / { prep[k]=$2 }
/^(ASYNC|REPLAY) / {
    if (NF!=5 || $2<0 || $2>22 || $3<=0 || $4<=0 || $5<=0 || prep[k]<=0) bad=1
    key=k " " $1
    if (seen[key,$2]++) bad=1
    for (c=3;c<=5;c++) ns[key,c,$2]=$c+0
    if (csv) printf "%s,%d,%s,%s,%d,%d,%d,%d,%s\n",panel,n,mode,$1,$2,$3,$4,$5,($1=="REPLAY"?prep[k]:"") > csv
}
/^COMMITS / { if (!tiers || $2!=n*2) bad=1; commits[k]++ }
/^VERIFIED / {
    if ($2!=n*368 || $3!=n*(tiers?33:46)) bad=1
    verified[k]++
}
/^RESIDENT_PASS$/ {ok=1}
END {
    if (!ok || bad || length(cases)!=(single?4:8) || length(seen)!=(single?184:368)) exit 1
    print "panel chains precision async_M/s graph_M/s gain_pct async_submit_us graph_submit_us graph_setup_us async_gpu_us graph_gpu_us"
    for (k in cases) {
        if (verified[k]!=2 || (tiers && commits[k]!=2)) exit 1
        a=k " ASYNC"; b=k " REPLAY"
        printf "%s %.3f %.3f %.4f %.3f %.3f %.3f %.3f %.3f\n", k, 16e9/med(a,4),16e9/med(b,4),100*(med(a,4)/med(b,4)-1),med(a,5)/1000,med(b,5)/1000,prep[k]/1000,med(a,3)/1000,med(b,3)/1000
    }
}

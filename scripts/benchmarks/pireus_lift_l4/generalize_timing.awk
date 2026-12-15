# Consume stdout of run followed by reverse. Host ns include completion.
/^MODEL canary / { exit }
$1=="MODEL" { order=$2; model=$3 }
/^CASE / { panel=$2; lanes=$3 }
/^RESIDENT_PASS$/ { passes++ }
/^(ASYNC|REPLAY) / {
    k=model "," lanes "," $1
    if (seen[order,panel,k,$2]++ || $2<0 || $2>22 || $4<=0) bad=1
    if ($2>=2) times[k,++n[k]]=$4
}
END {
    models=dual?6:gates?8:phases?7:6
    if (bad || passes!=2*models || length(seen)!=368*models || length(n)!=4*models) exit 1
    print "model,lanes,method,median_host_ns,gsteps_s"
    for (k in n) {
        if (n[k]!=84) exit 1
        for(i=1;i<=84;i++) {
            v=times[k,i]
            j=i
            while (j>1 && a[j-1]>v) {a[j]=a[j-1];j--}
            a[j]=v
        }
        med=(a[42]+a[43])/2
        printf "%s,%.1f,%.6f\n",k,med,16000000/med
    }
}

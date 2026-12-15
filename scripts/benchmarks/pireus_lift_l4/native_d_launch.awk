# Groups contain eight independent pairs, one million steps per kernel.
# Init, graph setup, poisoning and verification are outside timed groups.
function median(key, col,    i,j,v,a) {
    for (i=1; i<=21; i++) {
        v=times[key,col,i]
        j=i
        while (j>1 && a[j-1]>v) {a[j]=a[j-1]; j--}
        a[j]=v
    }
    return a[11]
}
BEGIN {
    mode[0]="Q20"; mode[1]="Q18+fallback"
    path[0]="sync"; path[1]="async"; path[2]="graph"
    if (csv) print "panel,chains,precision,path,rep,event_ns,host_ns,submit_ns" >csv
}
/^(NORMAL|STRESS)$/ {panel=$1}
/^PASS / {checks++}
/^GRAPH_NS / && $2!=256 {
    if ($5<=0) bad=1
    prep[panel,$2,$4]=$5
}
/^GROUP / {
    if (NF!=8 || ($2!=250 && $2!=4000) || !($3 in mode) || !($4 in path) ||
        $5<0 || $5>22 || $6<=0 || $7<=0 || ($4 && $8<=0)) bad=1
    key=panel " " $2 " " mode[$3] " " path[$4]
    if (seen[key,$5]++) bad=1
    if (csv) printf "%s,%d,%s,%s,%d,%d,%d,%s\n", panel,$2,mode[$3],path[$4],$5,$6,$7,($4 ? $8 : "") >csv
    if ($5<2) next
    i=++count[key]
    for (c=6;c<=8;c++) times[key,c,i]=$c+0
}
/^GROUPS_PASS$/ {ok=1}
END {
    if (!ok || bad || checks!=14 || length(count)!=24 || length(seen)!=552 || length(prep)!=8) exit 1
    print "panel chains precision path event_us/kernel host_us/kernel submit_us/group host_Msteps/s graph_setup_us"
    for (key in count) {
        if (count[key]!=21) exit 1
        split(key,field," ")
        wall=median(key,7)
        setup=prep[field[1],field[2],(field[3]=="Q20"?0:1)]
        printf "%s %.4f %.4f %s %.3f %s\n", key,median(key,6)/16000,wall/16000,\
            (field[4]=="sync"?"-":sprintf("%.3f",median(key,8)/1000)),16e9/wall,\
            (field[4]=="graph"?sprintf("%.3f",setup/1000):"-")
    }
}

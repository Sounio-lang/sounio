# Generate the key set independently of the estimator code.
BEGIN {
    FS="\t"
    split("P5 P4 NR5", variants, " ")
    split("ALL AUD Vis SomMot DorsAttn SalVentAttn Limbic Cont Default", regions, " ")
    split("E0 ET EL ED N1 N2 N3 N4 N5", est, " ")
    split("idiff iself iothers p acc", point, " ")
    for (v in variants) for (r in regions) {
        prefix=variants[v] FS regions[r] FS
        n=(variants[v]=="P4" ? 4 : 5)
        boot=(variants[v]!="NR5" && regions[r] ~ /^(ALL|AUD|SomMot|Default|Cont)$/)
        for (e in est) {
            for (q in point) want[prefix est[e] "." point[q]]=1
            if (boot) want[prefix est[e] ".se"]=1
            if (e<=4 && r<=2) for (i=1;i<=n;i++) {
                want[prefix est[e] ".d." i]=1
                for (j=1;j<=n;j++) want[prefix est[e] ".sim." i "." j]=1
            }
        }
        for (g=1;g<=5;g++) {
            want[prefix "G" g]=1
            if (boot) want[prefix "G" g ".se"]=1
        }
    }
    split("feat.I_EL feat.O_EL feat.eta_w feat.eta_i feat.q_leak feat.rho_1 EL.corrected EL.in_range", feat, " ")
    for (i in feat) want["P5" FS "ALL" FS feat[i]]=1
    for (s=1;s<=5;s++) for (i=0;i<2;i++) {
        prefix="P5" FS "AUD" FS (i ? "hi." : "hs.") s "."
        want[prefix "h"]=1
        for (q=0;q<4;q++) want[prefix "A" q]=1
    }
}
NR==1 { if ($0!="variant\tregion\tquantity\tvalue") bad=1; next }
{
    key=$1 FS $2 FS $3
    if (NF!=4 || !(key in want) || ($4!="NA" && $4 !~ /^-?[0-9]+([.][0-9]+)?([eE][+-]?[0-9]+)?$/)) {
        print "unexpected row", NR, $0 > "/dev/stderr"
        bad=1
    }
    delete want[key]
}
END {
    for (key in want) { print "missing key", key > "/dev/stderr"; bad=1; break }
    exit bad
}

# Consume the contract TSV in cell/replicate order. Report available-case
# medians, with explicit denominators for a J affected by NA.
BEGIN {
    FS = "\t"
    print "| cell | ALL.G1 | ALL.G2 | ALL.G3 | ALL.G4 | ALL.G5 | AUD.G1 | AUD.G2 | AUD.G3 | AUD.G4 | AUD.G5 | J1 | J2 | J3 | J4 | J5 |"
    print "|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"
}
function insert(k,v,    i) {
    if (v == "NA") return
    i = ++count[k]
    while (i > 1 && ordered[k,i-1] > v+0) {
        ordered[k,i] = ordered[k,i-1]
        i--
    }
    ordered[k,i] = v+0
}
NR > 1 {
    for (reg=0; reg<2; reg++) {
        base=3+reg*11
        neg=0
        for (j=4; j<=8; j++) neg+=$(base+j)
        insert(reg*5+1,$(base+2)-$base)
        insert(reg*5+2,$(base+2)-$(base+1))
        insert(reg*5+3,$(base+1)-neg/5)
        insert(reg*5+4,$(base+2)-$(base+3))
        insert(reg*5+5,$(base+1)-$base)
    }
    for (j=1; j<=5; j++) insert(10+j,$(28+j))
    if ($2==199) {
        printf "| %d |",$1
        for (k=1; k<=15; k++) {
            n=count[k]
            if (!n) printf " NA (0/200) |"
            else {
                printf " %.17g",(ordered[k,int((n+1)/2)]+ordered[k,int((n+2)/2)])/2
                if (n<200) printf " (%d/200)",n
                printf " |"
            }
        }
        print ""
        delete count
        delete ordered
    }
}

Add `ontology::rdf12`, a feature-scoped RDF 1.2 data-model module with
version-label policy, directional language-tagged strings (datatype fixed to
`rdf:dirLangString`, nonempty language tag required), triple terms,
reification, and SPARQL 1.2 helper predicates (`LANGDIR`, `hasLANGDIR`,
`hasLANG`, `DATATYPE`, `lexical_value`, `STRLANGDIR`, and `is_triple`).

The canonical `rdf:dirLangString` datatype-IRI identifier
(`RDF_DIRLANGSTRING_DATATYPE_ID`) is allocated at 1005, the next free slot
after the RDF property block in `namespaces.sio`, so it cannot alias any
RDFS/OWL/SKOS identifier (an earlier draft value collided with
`IRI_SKOS_PREF_LABEL`).

`tests/stdlib/ontology/test_rdf12_model.sio` pins version policy (including
directional-literal support at the `1.2-basic` level), the `rdf:dirLangString`
datatype identity (including refusal of the `skos:prefLabel` IRI identifier as
a directional-literal datatype), valid and invalid directions, literal-term
identity, triple-term identity, reifier and statement subject/predicate
identity, and negative cases on both Madaros and lean_single. The ontology
README now distinguishes this implemented subset from the unimplemented
concrete syntaxes, SPARQL grammar, and protocols. No W3C conformance is
claimed and no official RDF/SPARQL test suite has been run.

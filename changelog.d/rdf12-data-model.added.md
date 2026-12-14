Add `ontology::rdf12`, a feature-scoped RDF 1.2 data-model module with
version-label policy, directional language-tagged strings, triple terms,
reification, and SPARQL 1.2 helper predicates (`LANGDIR`, `hasLANGDIR`,
`hasLANG`, `DATATYPE`, `lexical_value`, `STRLANGDIR`, and `is_triple`).

`tests/stdlib/ontology/test_rdf12_model.sio` pins valid and invalid directions,
literal-term identity, triple-term identity, reifier identity, version policy,
and negative cases on both Madaros and lean_single. The ontology README now
distinguishes this implemented subset from the unimplemented concrete syntaxes,
SPARQL grammar, and protocols. No W3C conformance is claimed and no official
RDF/SPARQL test suite has been run.

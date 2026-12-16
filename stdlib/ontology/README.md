# stdlib/ontology

Ontology facade.

## Backend
SNOMED CT/ICD-10 terminology via compiler resolver

## Functions
- `onto_is_a`: Check hierarchy
- `search`: Search terms
- `ancestors`: Get ancestors
- `mapping`: Term mappings

## Modules
- `elplus.sio`: role-aware EL+ boolean closure (verified engine; dense
  64-concept variant and sparse 4096-class Anatomy-profile variant)
- `temporal.sio`: qualitative temporal reasoning — the pointisable
  Allen interval relations (forward before / meets / overlaps / starts
  / during / finishes / equality; inverses by argument swap) encoded as
  EL+ role composition over interval endpoints, with a
  path-consistency consistency oracle (`temporal_consistent`) over the
  closed dense matrix.  Demo:
  `examples/clinical/pathway_temporal_demo.sio`; gate:
  `scripts/clinical_pathway_temporal_gate.sh`

## RDF 1.2 / SPARQL 1.2 feature matrix

Checked against RDF 1.2 Concepts (Candidate Recommendation Draft,
2026-11-16) and SPARQL 1.2 Query (Working Draft, 2026-12-11). This is a
feature-scoped implementation status, not a W3C conformance claim.

| Feature | Current status |
|---|---|
| `1.1`, `1.2`, and `1.2-basic` version labels | Implemented by `rdf12.sio`; unknown labels are rejected. `1.2-basic` supports directional literals and the version directive; only triple terms are excluded at that level |
| Directional language-tagged strings | `DirectionalLiteral`, `DIRECTION_LTR`, and `DIRECTION_RTL`; per RDF 1.2 the datatype is fixed to `rdf:dirLangString` (`RDF_DIRLANGSTRING_DATATYPE_ID`) and a nonempty language tag is required. Literal-term identity includes lexical value, datatype, language tag, and direction |
| `LANGDIR`, `hasLANGDIR`, `hasLANG`, `LANG`, `DATATYPE`, `STR`, and `STRLANGDIR` | `langdir`, `haslangdir`, `haslang`, `lang`, `datatype`, `lexical_value`, and `strlangdir` (which assigns the `rdf:dirLangString` datatype) |
| Triple terms in object position | `TripleTerm` supports IRI, blank-node, and directional-literal objects; ordinary non-directional literals and nested triple-term objects are outside the current subset |
| `rdf:reifies` | `Reification` and `rdf_reifies` keep reifier and statement identities separate |
| `TRIPLE` / `isTRIPLE` | `is_triple` recognizes `TERM_TRIPLE` |
| N-Triples/N-Quads parsing and serialization | Not implemented |
| SPARQL Protocol and Graph Store Protocol | Not implemented |
| Full SPARQL 1.2 query grammar/evaluation | Not implemented; `query.sio` remains a smaller custom subset |
| Official W3C RDF/SPARQL test-suite result | Not run; the module-level run-proof is `tests/stdlib/ontology/test_rdf12_model.sio` (`RDF12_MODEL_OK`) |

Datatype representations: `rdf12.sio` datatype fields are string-table
datatype-IRI identifiers (with the canonical `RDF_DIRLANGSTRING_DATATYPE_ID`
for `rdf:dirLangString`), not the `DT_*` codes used by `model.sio`'s
`Literal`. `RDF_DIRLANGSTRING_DATATYPE_ID` is allocated in the RDF slot range
of `namespaces.sio` (1005, after the 1001-1004 RDF property block) and is
disjoint from every RDFS/OWL/SKOS identifier block there, so no other
namespace IRI identifier can pass directional-literal datatype validation.
Mapping between the two representations is outside this slice.

The next implementation steps are concrete-syntax parsing/serialization and the
remaining SPARQL grammar and protocol work. Do not describe the current module
as a complete RDF 1.2 or SPARQL 1.2 engine until those steps and their official
test suites pass.

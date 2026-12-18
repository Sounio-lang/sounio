<!-- docs:meta
topic_id: repo.docs.guide.sounio-gotchas-pt
authority: repo_only
audience: users
last_validated: unvalidated
validated_by: none
source_of_truth: docs/governance/topic-registry.v1.json#repo.docs.guide.sounio-gotchas-pt
-->

# Armadilhas Comuns em Sounio (Gotchas)

O guia principal em inglês foi atualizado para o commit `faa353fb53626fba3c6ee585a7a82ea5dd52f205`: veja [SOUNIO_GOTCHAS.md](SOUNIO_GOTCHAS.md), [tutorial.md](tutorial.md) e [Compiler Diagnostics Reference](../reference/diagnostics.md).

Resumo dos pontos verificados no compilador **Madaros**:

1. **`&!T` em vez de `&mut T` (`E287`)**: referências exclusivas usam `&!T` (`tests/compile-fail/diagnostic_e287_mut_ref.sio`).
2. **`var` em vez de `let mut` (`E003`, `E040`)**: `let` é imutável; variáveis mutáveis usam `var`.
3. **Efeitos explícitos (`E035`, `E170`, `E236`)**: declare `with IO, Mut, Div, Panic, Epistemic, Correlated` conforme as operações usadas.
4. **Sem macros do Rust (`E043`)**: use `println(...)` e `assert(...)`, não `println!(...)` ou `assert!(...)`.
5. **Identidade Knightiana obrigatória (`E335`, `E337`)**: `knight(name, lo, hi, identity: quantity | occurrence(author("label")))` — omitir `identity:` causa `E335`; passar outra chave a `occurrence(...)` causa `E337` (`self-hosted/check/check.sio:15450-15557`).
6. **Liberação de zero provado (`E314`)**: `quantity` cancela simbolicamente (`q1 - q2`, `0.1 * q1 + 0.2 * q1 - 0.3 * q1`); `occurrence(author(...))` nunca cancela (`s - s` falha com `E314`; apenas `0.0 * s` (`Zd`) tem coeficiente zero provado).
7. **Incerteza correlacionada (`E230`) e `f64` em runtime (`E313`)**: operações independentes sobre fontes compartilhadas falham com `E230`; `Knowledge<f64> op f64` com `f64` não constante falha com `E313`.
8. **Impressão (`E310`) e conversão (`E270`)**: imprima `k.value` / `k.variance` / `k.confidence` em vez de `k`; use `print_int` / `print_f64` em vez de `as string`.
9. **Observação sobre mitos antigos**: ponto e vírgula é aceito como separador (`self-hosted/parser/stmts.sio`), menos unário (`-x`) funciona diretamente, e Madaros suporta genéricos explícitos (`first::<i64, i64>`), enums com payload não genéricos (`KL-20`) e manipuladores de efeitos escalares `i64` (`S07_EFFECT_HANDLERS.md`).

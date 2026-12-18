/**
 * Visible FAQ and FAQPage JSON-LD for /learn/effects/.
 * The strings are the page text. Do not paraphrase one side only.
 */
export const EFFECTS_FAQ = [
  {
    question: 'What is an effect system?',
    answer: "An effect system tracks a function's side effects in its type so the compiler can check them.",
  },
  {
    question: 'Is the compiler internals page the effect system?',
    answer:
      'No. This page is the effect system for learners. The effect checker internals page, at /learn/compiler/effect-system/, is the source map of the checker.',
  },
  {
    question: 'Does Sounio have algebraic effects?',
    answer:
      "Yes, in a limited form. Sounio's default Madaros compiler checks declared effects in function signatures and implements deep effect handlers whose continuations resume at most once. Multi-shot continuations and row-polymorphic effects are not supported. Handlers are restricted to a subset: scalar integer values, with the perform inside the handled body.",
  },
  {
    question: 'Which effects are checked?',
    answer:
      'A closed list of 30 built-in names (ids 0-29). IO, Mut, Div and Panic are the common ones. A declared effect outside that list is checked too, unless the name is held.',
  },
  {
    question: 'Is it row-polymorphic like Koka?',
    answer:
      'No. TyEffectVar and TyEffectRow exist and nothing calls them. Madaros checks a set of at most eight effects per function. lean_single checks a bitmask.',
  },
  {
    question: 'Can a pure function call an IO function?',
    answer:
      'No. The caller must declare IO. Both engines report E035, "effect not declared in function signature".',
  },
  {
    question: 'Are effects inferred?',
    answer:
      'Named functions are not inferred by default. A missing with clause is E035 on both engines. Closure effects are inferred onto the closure signature. Cross-function inference for named functions runs only when SOUNIO_EFFECT_INFER=1, and that flag is off by default.',
  },
  {
    question: 'Do handlers resume (one-shot / multi-shot)?',
    answer:
      'On Madaros, handlers are deep and a continuation is linear one-shot. Resume at most once on each path. Zero uses are allowed. Twice is a compile error. Multi-shot continuations are not a goal.',
  },
  {
    question: 'Where is the implementation?',
    answer:
      'The call check is effects_subset in self-hosted/check/effects.sio. Declared effects are registered by checker_collect_effect_def_inplace in self-hosted/check/check.sio. The source map is /learn/compiler/effect-system/.',
  },
];

export function effectsFaqPage() {
  return {
    '@context': 'https://schema.org',
    '@type': 'FAQPage',
    mainEntity: EFFECTS_FAQ.map(({ question, answer }) => ({
      '@type': 'Question',
      name: question,
      acceptedAnswer: {
        '@type': 'Answer',
        text: answer,
      },
    })),
  };
}

/**
 * Visible answer and FAQPage JSON-LD for /learn/compiler/effect-system/.
 * One question per locale. The component renders the same string the schema
 * carries for that locale. English is the source; the other locales translate it.
 */
export const EFFECT_CHECKER_ALGEBRAIC_FAQ_BY_LOCALE = {
  en: {
    question: 'Does Sounio have algebraic effects?',
    answer:
      "Yes, in a limited form. Sounio's default Madaros compiler checks declared effects in function signatures and implements deep effect handlers whose continuations resume at most once. Multi-shot continuations and row-polymorphic effects are not supported. Handlers are restricted to a subset: scalar integer values, with the perform inside the handled body.",
  },
  pt: {
    question: 'A Sounio tem efeitos algébricos?',
    answer:
      'Sim, de forma limitada. O compilador padrão Madaros da Sounio verifica os efeitos declarados nas assinaturas das funções e implementa handlers de efeito profundos, cujas continuações retomam no máximo uma vez. Continuações multi-shot e efeitos row-polymorphic não são suportados. Os handlers ficam restritos a um subconjunto: valores inteiros escalares, com o perform dentro do corpo tratado.',
  },
  el: {
    question: 'Έχει η Sounio αλγεβρικά εφέ;',
    answer:
      'Ναι, σε περιορισμένη μορφή. Ο προεπιλεγμένος μεταγλωττιστής Madaros της Sounio ελέγχει τα δηλωμένα εφέ στις υπογραφές συναρτήσεων και υλοποιεί βαθείς handlers εφέ, των οποίων οι continuations συνεχίζουν το πολύ μία φορά. Οι continuations multi-shot και τα εφέ row-polymorphic δεν υποστηρίζονται. Οι handlers περιορίζονται σε ένα υποσύνολο: βαθμωτές ακέραιες τιμές, με το perform μέσα στο χειριζόμενο σώμα.',
  },
  zh: {
    question: 'Sounio 有代数效果吗？',
    answer:
      '有，形式有限。Sounio 的默认编译器 Madaros 检查函数签名中已声明的效果，并实现深层效果 handler，其延续最多恢复一次。不支持 multi-shot 延续，也不支持 row-polymorphic 效果。handler 限于一个子集：标量整数值，perform 位于被处理的函数体之内。',
  },
  ja: {
    question: 'Sounio に代数的エフェクトはありますか？',
    answer:
      'はい、限られた形であります。Sounio の既定コンパイラ Madaros は、関数シグネチャに宣言されたエフェクトを検査し、継続がたかだか一度再開する深いエフェクトハンドラを実装します。マルチショット継続と row-polymorphic なエフェクトはサポートされません。ハンドラは部分集合に制限されます。値はスカラー整数で、perform は処理される本体の中にあります。',
  },
  es: {
    question: '¿Sounio tiene efectos algebraicos?',
    answer:
      'Sí, de forma limitada. El compilador predeterminado Madaros de Sounio comprueba los efectos declarados en las firmas de las funciones e implementa manejadores de efectos profundos, cuyas continuaciones se reanudan como máximo una vez. Las continuaciones multi-shot y los efectos row-polymorphic no están soportados. Los manejadores quedan restringidos a un subconjunto: valores enteros escalares, con el perform dentro del cuerpo manejado.',
  },
  'zh-hk': {
    question: 'Sounio 有代數效果嗎？',
    answer:
      '有，形式有限。Sounio 的預設編譯器 Madaros 檢查函數簽名中已宣告的效果，並實作深層效果 handler，其延續最多恢復一次。不支援 multi-shot 延續，也不支援 row-polymorphic 效果。handler 限於一個子集：純量整數值，perform 位於被處理的函數體之內。',
  },
};

export const EFFECT_CHECKER_ALGEBRAIC_FAQ = EFFECT_CHECKER_ALGEBRAIC_FAQ_BY_LOCALE.en;

export function algebraicFaqFor(locale) {
  return EFFECT_CHECKER_ALGEBRAIC_FAQ_BY_LOCALE[locale] ?? EFFECT_CHECKER_ALGEBRAIC_FAQ;
}

export function effectCheckerFaqPage(locale = 'en') {
  const faq = algebraicFaqFor(locale);
  return {
    '@context': 'https://schema.org',
    '@type': 'FAQPage',
    mainEntity: [
      {
        '@type': 'Question',
        name: faq.question,
        acceptedAnswer: {
          '@type': 'Answer',
          text: faq.answer,
        },
      },
    ],
  };
}

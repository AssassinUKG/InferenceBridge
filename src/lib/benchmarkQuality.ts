export const QUALITY_CASES = [
  {
    id: "quality_logic", name: "Logic", description: "Solves ordering and deductive reasoning problems.",
    questions: [
      "Maya arrived before Noah. Ava arrived after Noah and before Leo. Who arrived third? Use the lowercase first name.",
      "Every lamp in stock is inspected. Some inspected items are returned. Does it follow that some lamps are returned? Answer yes or no.",
      "A three-digit code has a tens digit twice its hundreds digit. Its ones digit is one less than its tens digit. The digits sum to 14. What is the code?",
    ],
    answers: ["ava", "no", 365],
  },
  {
    id: "quality_code", name: "Code reading", description: "Predicts the exact output of short programs.",
    questions: [
      "Python: xs = [2, 5, 8, 11]; print(sum(n // 2 for n in xs if n % 2 == 0) + xs[-1]). What integer is printed?",
      "JavaScript: let a = [1, 2]; let b = a; a = [...a, 3]; b.push(4); console.log(a.length + b[2]);. What integer is printed?",
      "Python: print(''.join(reversed('puzzle'[1:5]))). What string is printed?",
    ],
    answers: [16, 7, "lzzu"],
  },
  {
    id: "quality_data", name: "Data and arithmetic", description: "Computes values from prices, rates and records.",
    questions: [
      "Three items cost £14 each and one costs £9. A £7 voucher is applied before 25% tax. What whole number of pounds is charged?",
      "One tap fills 20 litres per minute and a drain removes 8 litres per minute. Starting with 16 litres, how many litres are present after 7 minutes?",
      "Warehouse A shipped 12 orders and returned 3. B shipped 18 and returned 6. C shipped 20 and returned 4. Which warehouse kept the highest fraction of shipped orders? Use its lowercase letter.",
    ],
    answers: [55, 100, "c"],
  },
  {
    id: "quality_instructions", name: "Following instructions", description: "Applies selection and formatting rules to records.",
    questions: [
      "Records in order are amber/open/2, teal/closed/5, plum/open/4, jade/open/1. Give the lowercase colour of the second open record.",
      "Apply these steps to the lowercase word lantern: remove the first and last letters, then reverse the remaining letters. Give the result.",
      "Use the codes red=9, blue=2, green=5. Read the colours green, red, blue and concatenate the corresponding digits in that order. Give the resulting integer.",
    ],
    answers: ["plum", "retna", 592],
  },
] as const;

export type QualityCaseId = (typeof QUALITY_CASES)[number]["id"];

export function makeQualityCasePrompt(questions: readonly string[]) {
  return `Answer all three questions. Return only a JSON array of three answers in order, with numbers as JSON numbers and text as JSON strings.\n${questions.map((question, index) => `${index + 1}. ${question}`).join("\n")}`;
}

export function scoreQualityAnswers(response: string, answers: readonly (number | string)[]) {
  let parsed: unknown;
  try { parsed = JSON.parse(response.trim().replace(/^<think>[\s\S]*?<\/think>\s*/i, "")); } catch { /* Invalid output earns zero. */ }
  if (!Array.isArray(parsed) || parsed.length !== answers.length) {
    return { passed: false, score: 0, note: "Expected a JSON array containing exactly three answers." };
  }
  const correct = answers.filter((answer, index) => parsed[index] === answer).length;
  return { passed: correct === answers.length, score: correct / answers.length, note: `${correct}/${answers.length} exact answers.` };
}

export function summarizeQualityChecks(rows: readonly {
  modelKey: string; model: string; context: number; testId: string; status: string; score: number | null;
}[]) {
  const groups = new Map<string, { model: string; context: number; cases: Map<QualityCaseId, number> }>();
  for (const row of rows) {
    const test = QUALITY_CASES.find(candidate => candidate.id === row.testId);
    if (!test) continue;
    const key = JSON.stringify([row.modelKey, row.context]);
    const group = groups.get(key) ?? { model: row.model, context: row.context, cases: new Map<QualityCaseId, number>() };
    if ((row.status === "passed" || row.status === "failed") && row.score != null && Number.isFinite(row.score)) {
      group.cases.set(test.id, Math.max(0, Math.min(1, row.score)));
    }
    groups.set(key, group);
  }
  return [...groups.entries()].map(([key, group]) => {
    const answersPerCase = QUALITY_CASES[0].answers.length;
    const total = QUALITY_CASES.length * answersPerCase;
    const correct = Math.round([...group.cases.values()].reduce((sum, score) => sum + score * answersPerCase, 0));
    const complete = group.cases.size === QUALITY_CASES.length;
    return {
      key, model: group.model, context: group.context, correct, total,
      checked: group.cases.size * answersPerCase,
      percent: complete ? Math.round(100 * correct / total) : null,
      cases: QUALITY_CASES.map(test => ({ name: test.name, correct: group.cases.has(test.id) ? Math.round(group.cases.get(test.id)! * answersPerCase) : null })),
      answersPerCase,
    };
  });
}

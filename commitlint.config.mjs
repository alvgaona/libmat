import conventional from "@commitlint/config-conventional";

const [level, when, types] = conventional.rules["type-enum"];

export default {
  extends: ["@commitlint/config-conventional"],
  rules: { "type-enum": [level, when, [...types, "bench"]] },
};

// usage: node preprocess.mjs WIDTH HEIGHT OUTPUT < rgb-bytes
import { readFileSync, writeFileSync } from "node:fs";
import { checkQuality, preprocess } from "../web/pipeline.js";

const [width, height, target] = process.argv.slice(2);
const img = { data: new Uint8Array(readFileSync(0)), width: +width, height: +height };
writeFileSync(target, preprocess(img).data);
console.log(JSON.stringify(checkQuality(img)));

#!/bin/bash
set -eu
node --input-type=module -e 'import {htmlVisibleText} from "./website/scripts/html-visible-text.mjs"; if (htmlVisibleText("İ<ScRiPt>hidden</sCrIpT>x") !== "İx") process.exit(1)'

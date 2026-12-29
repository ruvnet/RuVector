import { vi, afterAll } from "vitest";
import dotenv from "dotenv";
import { resolve } from "path";
import fs from "fs";

// Load the optional local .env file. It is gitignored, so it does not exist in CI;
// tests must not depend on it, they only get its values when a developer has one.
const envPath = resolve(__dirname, "../../.env");
const hasEnvFile = fs.existsSync(envPath);
if (hasEnvFile) dotenv.config({ path: envPath });
const envVars = hasEnvFile ? dotenv.parse(fs.readFileSync(envPath, "utf-8")) : {};

// $lib/server/models discovers models from `${OPENAI_BASE_URL}/models` when it is imported.
// Tests must not depend on a live provider, so point discovery at a placeholder base URL
// and answer its /models request with a fixed list. Every other request goes to the real fetch.
const TEST_OPENAI_BASE_URL = "http://openai.test.invalid/v1";
const TEST_MODELS = {
	object: "list",
	data: [{ id: "test-org/test-model", object: "model", owned_by: "test-org" }],
};
const realFetch = globalThis.fetch;
globalThis.fetch = (async (input: RequestInfo | URL, init?: RequestInit) => {
	const url = input instanceof Request ? input.url : String(input);
	if (url === `${TEST_OPENAI_BASE_URL}/models`) {
		return new Response(JSON.stringify(TEST_MODELS), {
			status: 200,
			headers: { "content-type": "application/json" },
		});
	}
	return realFetch(input, init);
}) as typeof fetch;

// Separate public and private variables
const publicEnv = {};
const privateEnv = {};

for (const [key, value] of Object.entries(envVars)) {
	if (key.startsWith("PUBLIC_")) {
		publicEnv[key] = value;
	} else {
		privateEnv[key] = value;
	}
}

vi.mock("$env/dynamic/public", () => ({
	env: publicEnv,
}));

vi.mock("$env/dynamic/private", async () => {
	return {
		env: {
			// Defaults the gitignored .env normally provides (upstream chat-ui .env value).
			OPENID_NAME_CLAIM: "name",
			...privateEnv,
			OPENAI_BASE_URL: TEST_OPENAI_BASE_URL,
			// RVF store uses in-memory for tests (no file path = no persistence)
			RVF_DB_PATH: "",
		},
	};
});

afterAll(async () => {
	// No cleanup needed — RVF store is in-memory for tests
});

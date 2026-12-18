import { describe, expect, it } from "vitest";
import {
	describeBearing,
	describeMapHeading,
	describeTurn,
	validateLocalInstruction,
} from "../../../.pi/extensions/vln-console.ts";

describe("WorldWalker console helpers", () => {
	it("normalizes movement instructions and rejects missing or oversized input", () => {
		expect(validateLocalInstruction("  原地左转90度\n")).toBe("原地左转90度");
		expect(() => validateLocalInstruction("  ")).toThrow();
		expect(() => validateLocalInstruction("向".repeat(121))).toThrow();
	});

	it("reports displacement, body turns and compass angles in their own reference frames", () => {
		expect(describeBearing(0, 30)).toBe("无（未发生平面位移）");
		expect(describeBearing(1, -90)).toBe("正左方（90°）");
		expect(describeBearing(1, 135)).toBe("右后方（135°）");
		expect(describeTurn(90)).toBe("右转 90°");
		expect(describeMapHeading(-90)).toBe("西（270°）");
	});
});

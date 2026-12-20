import assert from "node:assert/strict";
import { test } from "node:test";
import { RoundedBoxGeometry } from "three/addons/geometries/RoundedBoxGeometry.js";
import { createRoundedBoxBuilder } from "../src/lib/rounded-box.ts";

for (const segments of [1, 2, 4]) {
  test(`rounded room meshes match Three.js at ${segments} corner segments`, () => {
    const build = createRoundedBoxBuilder();
    const cases = [
      [[18, .015, .035], .005], // Floor seam
      [[1.25, 2.3, .48 + Math.log2(45) * .09], .11], // Variable book thickness
      [[4.8, 1.2, .34], .2], // Radius limited by the depth of the search sign
      [[.28, 7.5, 1.35], .06],
    ];
    for (const [size, radius] of cases) {
      const actual = build(size, segments, radius).toNonIndexed();
      const expected = new RoundedBoxGeometry(...size, segments, radius);
      for (const key of ["position", "normal"]) {
        assert.deepEqual(actual.getAttribute(key).array, expected.getAttribute(key).array);
      }
    }
  });
}

test("boxes share their topology but retain independent positions", () => {
  const build = createRoundedBoxBuilder();
  const a = build([1, 2, 3], 2, .1);
  const b = build([4, 5, 6], 2, .2);
  assert.equal(a.index, b.index);
  assert.equal(a.getAttribute("normal"), b.getAttribute("normal"));
  assert.notEqual(a.getAttribute("position"), b.getAttribute("position"));
  assert.notEqual(a.index, build([1, 2, 3], 4, .1).index);
});

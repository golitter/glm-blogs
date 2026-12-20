import { BoxGeometry, BufferAttribute, BufferGeometry, Vector3 } from "three";

// The room uses solid colors. Its rounded boxes need the same triangles and normals
// as RoundedBoxGeometry, but no texture coordinates or duplicate triangle vertices.
function boxTemplate(segments: number) {
  const divisions = segments * 2 + 1;
  const grid = new BoxGeometry(1, 1, 1, divisions, divisions, divisions);
  const index = grid.getIndex();
  const positions = grid.getAttribute("position");
  const signs = Int8Array.from(positions.array, Math.sign);
  // An odd number of divisions leaves a centre strip spanning the flat faces.
  const inset = .5 / divisions;
  // Round to Float32 only after scaling by the radius, just like the original mesh.
  const directions = new Float64Array(signs.length);
  const direction = new Vector3();
  for (let i = 0; i < positions.count; i++) {
    direction.fromBufferAttribute(positions, i);
    direction.x -= signs[i * 3] * inset;
    direction.y -= signs[i * 3 + 1] * inset;
    direction.z -= signs[i * 3 + 2] * inset;
    direction.normalize().toArray(directions, i * 3);
  }
  const normals = new BufferAttribute(new Float32Array(directions), 3);

  return (size: [number, number, number], radius: number) => {
    const r = Math.min(radius, Math.min(...size) / 2);
    const half = size.map(length => length / 2 - r);
    const vertices = new Float32Array(signs.length);
    for (let i = 0; i < vertices.length; i++) {
      vertices[i] = half[i % 3] * signs[i] + directions[i] * r;
    }
    return new BufferGeometry()
      .setIndex(index)
      .setAttribute("normal", normals)
      .setAttribute("position", new BufferAttribute(vertices, 3));
  };
}

// Share immutable index and normal buffers only within one WebGL scene.
export function createRoundedBoxBuilder() {
  const templates = new Map<number, ReturnType<typeof boxTemplate>>();
  return (size: [number, number, number], segments: number, radius: number) => {
    let build = templates.get(segments);
    if (!build) {
      build = boxTemplate(segments);
      templates.set(segments, build);
    }
    return build(size, radius);
  };
}

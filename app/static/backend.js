// Analyses photographs with the Flask server. The static site swaps in web/backend.js.

export function prepare() {}

export async function analyse(file) {
  const body = new FormData();
  body.append("image", file);
  let response;
  try {
    response = await fetch("/api/predict", { method: "POST", body });
  } catch {
    throw new Error("The server did not answer. Check that it is still running, then add the photograph again.");
  }
  const data = await response.json();
  if (!response.ok) throw new Error(data.error);
  return data;
}

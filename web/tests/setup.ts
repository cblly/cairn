import { afterEach } from "vitest";
import { cleanup } from "@testing-library/react";

afterEach(() => {
  cleanup();
  window.location.hash = "";
  delete (window as { ethereum?: unknown }).ethereum;
});

import { StrictMode } from "react";
import { createRoot } from "react-dom/client";
import "@fontsource-variable/geologica/full.css";
import "../src/styles/tokens.css";
import "../src/styles/base.css";
import "../src/styles/diagnostics.css";
import { DiagnosticsApp } from "./DiagnosticsApp";

const container = document.getElementById("root");
if (!container) throw new Error("Root element #root not found");

createRoot(container).render(
  <StrictMode>
    <DiagnosticsApp />
  </StrictMode>,
);

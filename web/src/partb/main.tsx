import "@fontsource-variable/inter";
import "@fontsource-variable/space-grotesk";
import "../index.css";

import { StrictMode } from "react";
import { createRoot } from "react-dom/client";

import PartBApp from "./PartBApp";

createRoot(document.getElementById("root")!).render(
  <StrictMode>
    <PartBApp />
  </StrictMode>,
);

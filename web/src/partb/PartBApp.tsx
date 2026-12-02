import { MotionConfig } from "motion/react";

import { Footer } from "../components/layout/Footer";
import { Navbar } from "../components/layout/Navbar";
import { PartBDataProvider } from "./data";
import { Dataset } from "./sections/Dataset";
import { Hero } from "./sections/Hero";
import { HowItWorks } from "./sections/HowItWorks";
import { Links } from "./sections/Links";
import { Results } from "./sections/Results";
import { TryIt } from "./sections/TryIt";

const LINKS = [
  ["#try", "Live demo"],
  ["#results", "Results"],
  ["#how", "How it works"],
  ["#dataset", "Dataset"],
  ["#links", "Links"],
] as const;

export default function PartBApp() {
  return (
    <MotionConfig reducedMotion="user">
      <PartBDataProvider>
        <a href="#main" className="skip-link">
          Skip to content
        </a>
        <Navbar page="b" links={LINKS} />
        <main id="main">
          <Hero />
          <TryIt />
          <Results />
          <HowItWorks />
          <Dataset />
          <Links />
        </main>
        <Footer page="b" />
      </PartBDataProvider>
    </MotionConfig>
  );
}

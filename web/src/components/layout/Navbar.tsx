import { Menu, Moon, Sun, X } from "lucide-react";
import { useEffect, useState } from "react";

import { PART_B } from "../../config/partb";
import { SITE } from "../../config/site";
import { useTheme } from "../../hooks/useTheme";
import { GitHubIcon } from "./icons";
import { Logo } from "./Logo";

export type Page = "a" | "b";
type NavLink = readonly [href: string, label: string];

const PART_A_LINKS: readonly NavLink[] = [
  ["#demo", "Live demo"],
  ["#how", "How it works"],
  ["#performance", "Performance"],
  ["#dataset", "Dataset"],
  ["#links", "Links"],
  ["#about", "About"],
];

/** The two project parts, each on its own page. */
const TABS: readonly { page: Page; href: string; short: string; label: string }[] = [
  { page: "a", href: "/", short: "Part A", label: "Part A: CNN" },
  { page: "b", href: PART_B.path, short: "Part B", label: "Part B: RNN vs LSTM" },
];

function PartTabs({ current, className = "" }: { current: Page; className?: string }) {
  return (
    <div className={`rounded-xl border border-line bg-surface-2 p-1 ${className}`} role="navigation" aria-label="Project parts">
      <ul className="flex gap-1">
        {TABS.map((t) => {
          const active = t.page === current;
          return (
            <li key={t.page} className="flex-1">
              <a
                href={t.href}
                aria-current={active ? "page" : undefined}
                data-testid={`tab-part-${t.page}`}
                className={`block rounded-lg px-3 py-1.5 text-center text-xs font-semibold whitespace-nowrap transition-colors sm:text-sm ${
                  active ? "text-[var(--btn-ink)]" : "text-ink-2 hover:bg-surface-3 hover:text-ink"
                }`}
                style={active ? { background: "var(--grad-btn)" } : undefined}
              >
                <span className="lg:hidden">{t.short}</span>
                <span className="hidden lg:inline">{t.label}</span>
              </a>
            </li>
          );
        })}
      </ul>
    </div>
  );
}

export function Navbar({ page = "a", links = PART_A_LINKS }: { page?: Page; links?: readonly NavLink[] }) {
  const { dark, toggle } = useTheme();
  const [open, setOpen] = useState(false);

  useEffect(() => {
    if (!open) return;
    const close = (e: KeyboardEvent) => e.key === "Escape" && setOpen(false);
    window.addEventListener("keydown", close);
    return () => window.removeEventListener("keydown", close);
  }, [open]);

  return (
    <header className="sticky top-0 z-40 border-b border-line/70 bg-surface/90 backdrop-blur-md">
      <nav className="container-page flex h-16 items-center justify-between gap-3" aria-label="Main">
        <a href={page === "a" ? "#top" : "/"} className="shrink-0 rounded-lg" aria-label={page === "a" ? "FabricScan AI, back to top" : "FabricScan AI, Part A home"}>
          <Logo />
        </a>
        <PartTabs current={page} className="hidden sm:block" />
        <ul className="hidden items-center gap-0.5 xl:flex">
          {links.map(([href, label]) => (
            <li key={href}>
              <a href={href} className="relative rounded-lg px-2.5 py-2 text-sm font-medium text-ink-2 transition-colors after:absolute after:inset-x-2.5 after:bottom-1 after:h-0.5 after:origin-left after:scale-x-0 after:rounded-full after:bg-[image:var(--grad-line)] after:transition-transform after:duration-300 hover:text-ink hover:after:scale-x-100">
                {label}
              </a>
            </li>
          ))}
        </ul>
        <div className="flex items-center gap-1">
          {SITE.githubUrl && (
            <a href={SITE.githubUrl} target="_blank" rel="noreferrer" className="btn btn-ghost px-2.5" aria-label="Source code on GitHub">
              <GitHubIcon className="size-5" />
            </a>
          )}
          <button type="button" onClick={toggle} className="btn btn-ghost px-2.5" aria-label={dark ? "Switch to light mode" : "Switch to dark mode"}>
            {dark ? <Sun className="size-5" /> : <Moon className="size-5" />}
          </button>
          <button
            type="button"
            className="btn btn-ghost px-2.5 xl:hidden"
            aria-expanded={open}
            aria-controls="mobile-menu"
            aria-label={open ? "Close menu" : "Open menu"}
            onClick={() => setOpen((o) => !o)}
          >
            {open ? <X className="size-5" /> : <Menu className="size-5" />}
          </button>
        </div>
      </nav>
      {/* phones: the part tabs get their own row so they are always visible */}
      <div className="container-page pb-2 sm:hidden">
        <PartTabs current={page} />
      </div>
      {open && (
        <div id="mobile-menu" className="container-page border-t border-line pt-2 pb-3 xl:hidden">
          <ul>
            {links.map(([href, label]) => (
              <li key={href}>
                <a href={href} onClick={() => setOpen(false)} className="block rounded-lg px-3 py-3 text-base font-medium text-ink-2 hover:bg-surface-3 hover:text-ink">
                  {label}
                </a>
              </li>
            ))}
          </ul>
        </div>
      )}
    </header>
  );
}

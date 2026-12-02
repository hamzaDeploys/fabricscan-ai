import { expect, test } from "@playwright/test";

// Part B page: both ONNX models load in the browser, a real test review is classified, the results render,
// and the Part A / Part B tabs switch pages.
test("Part B: classify a review with both models", async ({ page }, testInfo) => {
  const shots = process.env.PARTB_SHOTS; // optional folder for screenshots
  await page.goto("/part-b/");
  await expect(page.getByTestId("tab-part-b").first()).toHaveAttribute("aria-current", "page");
  await expect(page.getByTestId("card-lstm")).toBeVisible();
  if (shots) await page.screenshot({ path: `${shots}/partb-top-${testInfo.project.name}.png` });

  await page.getByTestId("example-0").click();
  await expect(page.getByTestId("model-state")).toContainText("ready", { timeout: 60_000 });
  await expect(page.getByTestId("label-lstm")).toContainText(/Negative|Neutral|Positive/);
  await expect(page.getByTestId("label-rnn")).toContainText(/Negative|Neutral|Positive/);
  await expect(page.getByTestId("true-label")).toBeVisible();
  await expect(page.getByTestId("reading-chart").locator("svg polyline")).toHaveCount(2);

  await page.getByTestId("review-input").fill("Terrible quality, the seams ripped after one wash. Very disappointed.");
  await expect(page.getByTestId("label-lstm")).toContainText("Negative");
  if (shots) {
    await page.locator("#try").screenshot({ path: `${shots}/partb-try.png` });
    await page.locator("#results").screenshot({ path: `${shots}/partb-results.png` });
    await page.locator("#top").screenshot({ path: `${shots}/partb-hero.png` });
  }

  await page.locator("[data-testid=tab-part-a]:visible").click();
  await expect(page).toHaveURL(/\/$/);
  await expect(page.getByTestId("tab-part-a").first()).toHaveAttribute("aria-current", "page");
});

// Like Part A, the "YouTube" buttons play the site's own MP4 in a popup once PART_B.videoFile is set.
test("Part B: the YouTube card plays the presentation video in a popup", async ({ page }) => {
  await page.goto("/part-b/");
  const card = page.getByTestId("partb-link-youtube");
  const href = await card.getAttribute("href");
  test.skip(!href?.endsWith(".mp4"), "PART_B.videoFile is not set yet");
  await card.click();
  await expect(page.getByTestId("video-dialog")).toBeVisible();
  await expect(page.getByTestId("video-player")).toHaveAttribute("src", href!);
});

import { test, expect } from '@playwright/test';
import AxeBuilder from '@axe-core/playwright';

const health = { ready: false, feature_analysis_available: true, min_image_side: 256, max_upload_bytes: 10485760, disclaimer: 'Model score for one Stable Diffusion v1.5 dataset; not proof of authenticity; may be wrong on other generators, screenshots or compressed images.' };
const demoNotice = 'Development demonstration only. This is not an authorized Phase 7 research result.';
const png = Buffer.from('iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/x8AAwMCAO+a1ioAAAAASUVORK5CYII=', 'base64');

test('desktop and mobile workspace remain accessible without a model', async ({ page }) => {
  await page.route('**/api/health', route => route.fulfill({ json: health }));
  await page.route('**/api/analyze', route => route.fulfill({ json: { mode: 'feature_analysis', model_available: false, label: null, prediction: null, ai_probability: null, model: null, processed_size: 256, feature_analysis: { spectral_entropy: .4567, rapsd_ring_count: 3 }, warnings: [], spectrum_png: `data:image/png;base64,${png.toString('base64')}`, rapsd: { radius: [1, 64, 128], log_power: [3, 2, 1] } } }));
  await page.goto('/');
  await expect(page.getByText('no research model is connected yet')).toBeVisible();
  await page.screenshot({ path: 'test-results/workspace-desktop.png', fullPage: true });
  expect((await new AxeBuilder({ page }).withTags(['wcag2a', 'wcag2aa', 'wcag21aa']).analyze()).violations).toEqual([]);
  await page.getByLabel('Choose an image').setInputFiles({ name: 'feature-fixture.png', mimeType: 'image/png', buffer: png });
  await page.getByRole('button', { name: 'Analyze image' }).click();
  await expect(page.getByRole('heading', { name: 'Feature analysis only' })).toBeVisible();
  await expect(page.getByText('Research model not connected. AI vs Real prediction is unavailable. The visualizations below show model-independent frequency analysis.')).toBeVisible();
  await expect(page.getByRole('meter')).toHaveCount(0);
  expect((await new AxeBuilder({ page }).withTags(['wcag2a', 'wcag2aa', 'wcag21aa']).analyze()).violations).toEqual([]);
  await page.getByRole('button', { name: 'Remove image' }).click();
  await page.getByRole('button', { name: 'About the study' }).click();
  await expect(page.getByRole('heading', { name: 'Evidence in the frequency domain.' })).toBeVisible();
  await page.getByRole('button', { name: 'Analyze an image' }).click();
  await page.setViewportSize({ width: 390, height: 844 });
  await page.evaluate(() => document.activeElement?.blur());
  await page.screenshot({ path: 'test-results/workspace-mobile.png', fullPage: true });
  expect(await page.evaluate(() => document.documentElement.scrollWidth <= window.innerWidth)).toBe(true);
  expect((await new AxeBuilder({ page }).withTags(['wcag2a', 'wcag2aa', 'wcag21aa']).analyze()).violations).toEqual([]);
  const chooseImage = page.getByRole('button', { name: 'Choose an image' });
  await chooseImage.scrollIntoViewIfNeeded();
  await chooseImage.focus();
  await expect(chooseImage).toBeFocused();
  const opening = page.waitForEvent('filechooser');
  await chooseImage.press('Enter');
  await (await opening).setFiles([]);
});

test('analysis result, removal, and errors are usable with mocked synthetic responses', async ({ page }) => {
  await page.route('**/api/health', route => route.fulfill({ json: { ...health, ready: true, demo_mode: true, demo_notice: demoNotice } }));
  // Synthetic UI response only; no scientific prediction is claimed by this test.
  await page.route('**/api/analyze', route => route.fulfill({ json: { mode: 'development_demo', demo_mode: true, research_authorized: false, demo_notice: demoNotice, label: 'AI-generated', ai_probability: .92, model: 'frequency_svm', warnings: [], spectrum_png: `data:image/png;base64,${png.toString('base64')}`, rapsd: { radius: [1, 64, 128], log_power: [3, 2, 1] } } }));
  await page.goto('/');
  await page.getByLabel('Choose an image').setInputFiles({ name: 'synthetic-fixture.png', mimeType: 'image/png', buffer: png });
  await page.getByRole('button', { name: 'Analyze image' }).click();
  await expect(page.getByRole('heading', { name: 'AI-generated', exact: true })).toBeVisible();
  await expect(page.getByRole('meter')).toHaveAttribute('aria-valuenow', '92');
  await expect(page.getByText('Model: frequency_svm')).toBeVisible();
  await expect(page.getByText('DEVELOPMENT DEMO ONLY - NOT RESEARCH EVIDENCE')).toBeVisible();
  await expect(page.getByText(demoNotice)).toBeVisible();
  expect((await new AxeBuilder({ page }).withTags(['wcag2a', 'wcag2aa', 'wcag21aa']).analyze()).violations).toEqual([]);
  await page.route('**/api/analyze', route => route.fulfill({ json: { mode: 'development_demo', demo_mode: true, demo_notice: demoNotice, label: 'Real', ai_probability: .418, picture_probability: .935, file_notes: { ai_mark: null, camera: 'Apple iPhone 15' }, model: 'frequency_svm', warnings: [], spectrum_png: `data:image/png;base64,${png.toString('base64')}`, rapsd: { radius: [1, 64, 128], log_power: [3, 2, 1] } } }));
  await page.getByRole('button', { name: 'Analyze image' }).click();
  await expect(page.getByRole('heading', { name: 'Not sure', exact: true })).toBeVisible();
  await expect(page.getByRole('heading', { name: 'Real', exact: true })).toHaveCount(0);
  await expect(page.getByRole('meter')).toHaveAttribute('aria-valuenow', '41.8');
  await expect(page.getByText('Camera: Apple iPhone 15')).toBeVisible();
  await expect(page.getByText('Score from the picture alone: 93.5%')).toBeVisible();
  expect((await new AxeBuilder({ page }).withTags(['wcag2a', 'wcag2aa', 'wcag21aa']).analyze()).violations).toEqual([]);
  await page.getByRole('button', { name: 'Remove image' }).click();
  await expect(page.getByRole('meter')).toHaveCount(0);
  await page.route('**/api/analyze', route => route.fulfill({ status: 422, json: { detail: 'Image smaller than target: centered crop side 1 < 256' } }));
  await page.getByLabel('Choose an image').setInputFiles({ name: 'tiny.png', mimeType: 'image/png', buffer: png });
  await page.getByRole('button', { name: 'Analyze image' }).click();
  await expect(page.getByRole('alert')).toContainText('Image smaller than target');
});

test('a demo-only model names what it has learned on desktop and mobile', async ({ page }) => {
  // Made-up names; as many as a real record may hold, to check the layout.
  const learned = { ai_images: 12345, ai_tools: Array.from({ length: 60 }, (_, i) => `Example image tool ${i + 1}`), real_photos: 12345, photo_sources: ['Photo set A', 'Photo set B', 'Photo set C'] };
  await page.route('**/api/health', route => route.fulfill({ json: { ...health, ready: true, demo_mode: true, demo_notice: demoNotice, learned_from: learned, limits: 'It misses blurred images.', disclaimer: 'Model score for images from 60 AI tools; not proof of authenticity.' } }));
  await page.goto('/');
  await expect(page.getByText('60 AI TOOLS', { exact: true })).toBeVisible();
  await expect(page.getByText('Example image tool 60')).toBeHidden();
  await page.getByText('AI tools this model has learned').click();
  for (const width of [1280, 390]) {
    await page.setViewportSize({ width, height: 844 });
    await expect(page.getByText('Example image tool 60')).toBeVisible();
    expect(await page.evaluate(() => document.documentElement.scrollWidth <= window.innerWidth)).toBe(true);
    expect((await new AxeBuilder({ page }).withTags(['wcag2a', 'wcag2aa', 'wcag21aa']).analyze()).violations).toEqual([]);
    await page.screenshot({ path: `test-results/demo-only-${width}.png`, fullPage: true });
  }
  await page.getByRole('button', { name: 'About the study' }).click();
  await expect(page.getByText('It learned from 12,345 images by 60 AI tools')).toBeVisible();
  expect((await new AxeBuilder({ page }).withTags(['wcag2a', 'wcag2aa', 'wcag21aa']).analyze()).violations).toEqual([]);
});

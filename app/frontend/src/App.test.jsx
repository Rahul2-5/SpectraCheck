import React from 'react';
import { describe, it, expect, vi } from 'vitest';
import { render, screen, waitFor, fireEvent } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import App, { DEMO_LABEL, DISCLAIMER, FEATURE_ONLY_NOTICE, percent, unsureText } from './App.jsx';

const health = { ready: true, feature_analysis_available: true, min_image_side: 256, max_upload_bytes: 10485760, disclaimer: DISCLAIMER };
const prediction = { label: 'AI-generated', prediction: 1, ai_probability: .92, model: 'frequency_svm', warnings: [], spectrum_png: 'data:image/png;base64,AA==', rapsd: { radius: [1, 64, 128], log_power: [3, 2, 1] } };
const demoNotice = 'Development demonstration only. This is not an authorized Phase 7 research result.';
const demoPrediction = { ...prediction, mode: 'development_demo', demo_mode: true, research_authorized: false, demo_notice: demoNotice };
const featureAnalysis = { mode: 'feature_analysis', model_available: false, label: null, prediction: null, ai_probability: null, model: null, processed_size: 256, feature_analysis: { spectral_entropy: .4567, rapsd_ring_count: 3 }, warnings: [], spectrum_png: 'data:image/png;base64,AA==', rapsd: { radius: [1, 64, 128], log_power: [3, 2, 1] } };
// A demo-only profile describes its model in the health answer. The names are made up.
const learned = { ai_images: 1234, ai_tools: ['Tool A', 'Tool B', 'Tool C'], real_photos: 5678, photo_sources: ['Photo set A', 'Photo set B'] };
const demoOnlyHealth = { ...health, demo_mode: true, demo_notice: demoNotice, learned_from: learned, limits: 'It misses blurred images.', disclaimer: 'Model score for images from 3 AI tools; not proof of authenticity.' };
const response = data => ({ ok: true, json: async () => data });

describe('analysis workspace', () => {
  it('runs feature analysis when the research model is not connected', async () => {
    vi.stubGlobal('fetch', vi.fn(async url => response(url.endsWith('health') ? { ...health, ready: false } : featureAnalysis)));
    render(<App />);
    await waitFor(() => expect(screen.queryByText(/Connecting to local service/)).not.toBeInTheDocument());
    fireEvent.change(screen.getByLabelText('Choose an image'), { target: { files: [new File(['image'], 'photo.png', { type: 'image/png' })] } });
    expect(screen.getByText('photo.png')).toBeInTheDocument();
    const analyzeButton = screen.getByRole('button', { name: /analyze image/i });
    expect(analyzeButton).toBeEnabled();
    await userEvent.click(analyzeButton);
    expect(await screen.findByRole('heading', { name: 'Feature analysis only' })).toBeInTheDocument();
    expect(screen.getByText(FEATURE_ONLY_NOTICE)).toBeInTheDocument();
    expect(screen.getByText('256 × 256')).toBeInTheDocument();
    expect(screen.getByText('0.4567')).toBeInTheDocument();
    expect(screen.getByRole('img', { name: /centered log-power/i })).toBeInTheDocument();
    expect(screen.getByRole('img', { name: /radially averaged/i })).toBeInTheDocument();
    expect(screen.queryByRole('meter')).not.toBeInTheDocument();
    expect(screen.queryByText('AI-generated probability')).not.toBeInTheDocument();
    expect(screen.queryByText(DEMO_LABEL)).not.toBeInTheDocument();
  });
  it('promises a classification on the start page only when a model is connected', async () => {
    const promises = [/research model trained to distinguish/, /see how the research model classifies it/, /Estimate class/, /A measured prediction/];
    vi.stubGlobal('fetch', vi.fn(async () => response(health)));
    const connected = render(<App />);
    await waitFor(() => expect(screen.queryByText(/Connecting to local service/)).not.toBeInTheDocument());
    promises.forEach(text => expect(screen.getByText(text)).toBeInTheDocument());
    expect(screen.queryByText(/no research model is connected/)).not.toBeInTheDocument();
    connected.unmount();
    vi.stubGlobal('fetch', vi.fn(async () => response({ ...health, ready: false })));
    render(<App />);
    expect(await screen.findByText(/no research model is connected yet/)).toBeInTheDocument();
    promises.forEach(text => expect(screen.queryByText(text)).not.toBeInTheDocument());
    expect(screen.getByText(/Review features/)).toBeInTheDocument();
  });
  it('uploads the file and displays the server probability and spectra', async () => {
    const fetcher = vi.fn(async (url) => response(url.endsWith('health') ? health : prediction));
    vi.stubGlobal('fetch', fetcher);
    render(<App />);
    await waitFor(() => expect(screen.queryByText('Connecting to local service…')).not.toBeInTheDocument());
    const file = new File(['pixels'], 'photo.png', { type: 'image/png' });
    fireEvent.change(screen.getByLabelText('Choose an image'), { target: { files: [file] } });
    await userEvent.click(screen.getByRole('button', { name: /analyze image/i }));
    expect(await screen.findByRole('heading', { name: 'AI-generated' })).toBeInTheDocument();
    expect(screen.getByRole('meter')).toHaveAttribute('aria-valuenow', '92');
    expect(screen.getByText('frequency_svm', { exact: true })).toBeInTheDocument();
    expect(fetcher.mock.calls[1][1].body).toBe(file);
    expect(screen.queryByText(DEMO_LABEL)).not.toBeInTheDocument();
    expect(screen.getByRole('img', { name: /radially averaged/i })).toBeInTheDocument();
  });
  it.each([[0, '<0.1'], [0.0009, '<0.1'], [0.001, '0.1'], [0.72, '72.0'], [0.999, '99.9'], [0.9991, '>99.9'], [1, '>99.9']])('shows a score of %s as %s percent', async (score, text) => {
    expect(percent(score)).toBe(text);
    vi.stubGlobal('fetch', vi.fn(async url => response(url.endsWith('health') ? health : { ...prediction, ai_probability: score })));
    render(<App />);
    await waitFor(() => expect(screen.queryByText('Connecting to local service…')).not.toBeInTheDocument());
    fireEvent.change(screen.getByLabelText('Choose an image'), { target: { files: [new File(['pixels'], 'photo.png', { type: 'image/png' })] } });
    await userEvent.click(screen.getByRole('button', { name: /analyze image/i }));
    expect((await screen.findByText(text)).textContent).toBe(`${text}%`);
  });
  it.each([[0.19, 'Real', 'Real'], [0.2, 'Real', 'Not sure'], [0.418, 'Real', 'Not sure'], [0.5, 'AI-generated', 'Not sure'], [0.8, 'AI-generated', 'Not sure'], [0.81, 'AI-generated', 'AI-generated']])('answers a score of %s, which leans towards %s, with %s', async (score, label, answer) => {
    vi.stubGlobal('fetch', vi.fn(async url => response(url.endsWith('health') ? health : { ...prediction, label, ai_probability: score })));
    render(<App />);
    await waitFor(() => expect(screen.queryByText('Connecting to local service…')).not.toBeInTheDocument());
    fireEvent.change(screen.getByLabelText('Choose an image'), { target: { files: [new File(['pixels'], 'photo.png', { type: 'image/png' })] } });
    await userEvent.click(screen.getByRole('button', { name: /analyze image/i }));
    expect(await screen.findByRole('heading', { name: answer })).toBeInTheDocument();
    const unsure = answer === 'Not sure';
    expect(screen.getByText(unsure ? unsureText(label) : /selected research model’s prediction/)).toBeInTheDocument();
    expect(screen.queryAllByText(/The model cannot tell/)).toHaveLength(unsure ? 1 : 0);
    expect(screen.queryAllByRole('heading', { name: label })).toHaveLength(unsure ? 0 : 1);
  });
  it.each([
    [{ ai_mark: 'the settings of an AI image program', camera: null }, 'The file names an AI tool', /It contains the settings of an AI image program/, true],
    [{ ai_mark: null, camera: 'Apple iPhone 15' }, 'The file has camera data', /Camera: Apple iPhone 15/, true],
    [{ ai_mark: null, camera: null }, 'No helpful notes in the file', /counts for neither side/, false],
    [undefined, null, null, false],
  ])('explains the notes %o in the file', async (notes, title, text, changed) => {
    vi.stubGlobal('fetch', vi.fn(async url => response(url.endsWith('health') ? health : { ...prediction, file_notes: notes, picture_probability: .353 })));
    render(<App />);
    await waitFor(() => expect(screen.queryByText('Connecting to local service…')).not.toBeInTheDocument());
    fireEvent.change(screen.getByLabelText('Choose an image'), { target: { files: [new File(['pixels'], 'photo.png', { type: 'image/png' })] } });
    await userEvent.click(screen.getByRole('button', { name: /analyze image/i }));
    expect(await screen.findByRole('heading', { name: 'AI-generated' })).toBeInTheDocument();
    if (title) { expect(screen.getByText(title)).toBeInTheDocument(); expect(screen.getByText(text)).toBeInTheDocument(); }
    else expect(screen.queryByText(/in the file|The file/)).not.toBeInTheDocument();
    expect(screen.queryAllByText('Score from the picture alone: 35.3%')).toHaveLength(changed ? 1 : 0);
  });
  it('says when an image is too large for a reliable prediction', async () => {
    const caution = 'It often mistakes full-size phone and camera photos for AI-generated images.';
    const results = [{ ...prediction, caution }, { ...prediction, caution: null }];
    vi.stubGlobal('fetch', vi.fn(async url => response(url.endsWith('health') ? health : results.shift())));
    render(<App />);
    await waitFor(() => expect(screen.queryByText('Connecting to local service…')).not.toBeInTheDocument());
    fireEvent.change(screen.getByLabelText('Choose an image'), { target: { files: [new File(['pixels'], 'phone.jpg', { type: 'image/jpeg' })] } });
    await userEvent.click(screen.getByRole('button', { name: /analyze image/i }));
    expect(await screen.findByText('Large image: less reliable')).toBeInTheDocument();
    expect(screen.getByText(caution)).toBeInTheDocument();
    await userEvent.click(screen.getByRole('button', { name: /analyze image/i }));
    await waitFor(() => expect(screen.queryByText('Large image: less reliable')).not.toBeInTheDocument());
    expect(await screen.findByRole('heading', { name: 'AI-generated' })).toBeInTheDocument();
  });
  it.each([['a prediction', demoPrediction, 'AI-generated'], ['a feature-only result', { ...featureAnalysis, demo_mode: true, research_authorized: false, demo_notice: demoNotice }, 'Feature analysis only']])('labels %s from the development demo', async (_, result, heading) => {
    const fetcher = vi.fn(async (url) => response(url.endsWith('health') ? { ...health, demo_mode: true, demo_notice: demoNotice } : result));
    vi.stubGlobal('fetch', fetcher);
    render(<App />);
    await waitFor(() => expect(screen.queryByText('Connecting to local service…')).not.toBeInTheDocument());
    fireEvent.change(screen.getByLabelText('Choose an image'), { target: { files: [new File(['pixels'], 'photo.png', { type: 'image/png' })] } });
    await userEvent.click(screen.getByRole('button', { name: /analyze image/i }));
    expect(await screen.findByRole('heading', { name: heading })).toBeInTheDocument();
    expect(screen.getByText(DEMO_LABEL)).toBeInTheDocument();
    expect(screen.getByText(demoNotice)).toBeInTheDocument();
  });
  it('describes a demo-only model with its own record instead of the study', async () => {
    vi.stubGlobal('fetch', vi.fn(async url => response(url.endsWith('health') ? demoOnlyHealth : { ...demoPrediction, label: 'Real', ai_probability: .1 })));
    render(<App />);
    expect(await screen.findByText('3 AI TOOLS')).toBeInTheDocument();
    expect(screen.queryByText('SD 1.5 DATASET')).not.toBeInTheDocument();
    expect(screen.getByText(demoOnlyHealth.disclaimer, { exact: false })).toBeInTheDocument();
    expect(screen.getByText('Tool A, Tool B, Tool C')).toBeInTheDocument();
    fireEvent.change(screen.getByLabelText('Choose an image'), { target: { files: [new File(['pixels'], 'photo.png', { type: 'image/png' })] } });
    expect(screen.queryByText(/research model/)).not.toBeInTheDocument();
    await userEvent.click(screen.getByRole('button', { name: /analyze image/i }));
    expect(await screen.findByText('The demo model’s prediction for this image.')).toBeInTheDocument();
    expect(screen.getByText(/not a measure of authenticity\. “Real” only means .* more than the images by its 3 AI tools\. Shrunk copies .* harder to judge than the original file\./)).toBeInTheDocument();
    expect(screen.getByText(DEMO_LABEL)).toBeInTheDocument();
    await userEvent.click(screen.getByRole('button', { name: 'About the study' }));
    expect(screen.getByText(/separate model that is not part of the study\. It learned from 1,234 images by 3 AI tools and 5,678 real pictures \(Photo set A, Photo set B\)\./)).toBeInTheDocument();
    expect(screen.getByText(/It misses blurred images\./)).toBeInTheDocument();
  });
  it('names the demo model, not the research model, when its file is missing', async () => {
    vi.stubGlobal('fetch', vi.fn(async url => response(url.endsWith('health') ? { ...demoOnlyHealth, ready: false } : featureAnalysis)));
    render(<App />);
    expect(await screen.findByText(/no demo model is connected yet/)).toBeInTheDocument();
    fireEvent.change(screen.getByLabelText('Choose an image'), { target: { files: [new File(['pixels'], 'photo.png', { type: 'image/png' })] } });
    await userEvent.click(screen.getByRole('button', { name: /analyze image/i }));
    expect(await screen.findByText(/^Demo model not connected\. AI vs Real prediction is unavailable\./)).toBeInTheDocument();
    expect(screen.queryByText(/research model/i)).not.toBeInTheDocument();
  });
  it('keeps the study\'s wording for the research model', async () => {
    vi.stubGlobal('fetch', vi.fn(async url => response(url.endsWith('health') ? health : prediction)));
    render(<App />);
    await waitFor(() => expect(screen.queryByText('Connecting to local service…')).not.toBeInTheDocument());
    expect(screen.getByText('SD 1.5 DATASET')).toBeInTheDocument();
    expect(screen.getByText(DISCLAIMER, { exact: false })).toBeInTheDocument();
    expect(screen.queryByText('AI tools this model has learned')).not.toBeInTheDocument();
    fireEvent.change(screen.getByLabelText('Choose an image'), { target: { files: [new File(['pixels'], 'photo.png', { type: 'image/png' })] } });
    await userEvent.click(screen.getByRole('button', { name: /analyze image/i }));
    expect(await screen.findByText('A model probability is not a measure of authenticity.')).toBeInTheDocument();
    await userEvent.click(screen.getByRole('button', { name: 'About the study' }));
    expect(screen.getByText(/frequency model selected on validation accuracy/)).toBeInTheDocument();
    expect(screen.getByText(/One generator and one dataset/)).toBeInTheDocument();
  });
  it('rejects multiple or unsupported files and clears prior selection', async () => {
    vi.stubGlobal('fetch', vi.fn(async () => response(health)));
    render(<App />);
    const input = screen.getByLabelText('Choose an image');
    fireEvent.change(input, { target: { files: [new File(['x'], 'photo.png', { type: 'image/png' })] } });
    fireEvent.change(input, { target: { files: [new File(['x'], 'wrong.txt', { type: 'text/plain' })] } });
    expect(screen.getByRole('alert')).toHaveTextContent('Choose a JPEG, PNG, or WebP image.');
    expect(screen.queryByText('photo.png')).not.toBeInTheDocument();
    fireEvent.drop(screen.getByText(/bring an image/i).closest('.dropzone'), { dataTransfer: { files: [new File(['a'], 'a.png'), new File(['b'], 'b.png')] } });
    expect(screen.getByRole('alert')).toHaveTextContent('Choose one image at a time.');
  });
  it('shows API errors without inventing a result and supports retry', async () => {
    vi.stubGlobal('fetch', vi.fn(async url => url.endsWith('health') ? response(health) : { ok: false, json: async () => ({ detail: 'Image smaller than target: centered crop side 100 < 256' }) }));
    render(<App />);
    await waitFor(() => expect(screen.queryByText('Connecting to local service…')).not.toBeInTheDocument());
    fireEvent.change(screen.getByLabelText('Choose an image'), { target: { files: [new File(['x'], 'tiny.png', { type: 'image/png' })] } });
    await userEvent.click(screen.getByRole('button', { name: /analyze image/i }));
    expect(await screen.findByRole('alert')).toHaveTextContent('Image smaller than target');
    expect(screen.queryByRole('meter')).not.toBeInTheDocument();
    expect(screen.getByRole('button', { name: /analyze image/i })).toBeEnabled();
  });
  it('aborts a pending analysis when the image is removed', async () => {
    let pendingSignal;
    vi.stubGlobal('fetch', vi.fn(async (url, options) => {
      if (url.endsWith('health')) return response(health);
      pendingSignal = options.signal;
      return new Promise(() => {});
    }));
    render(<App />);
    await waitFor(() => expect(screen.queryByText('Connecting to local service…')).not.toBeInTheDocument());
    fireEvent.change(screen.getByLabelText('Choose an image'), { target: { files: [new File(['x'], 'photo.png', { type: 'image/png' })] } });
    await userEvent.click(screen.getByRole('button', { name: /analyze image/i }));
    await userEvent.click(screen.getByRole('button', { name: 'Remove image' }));
    expect(pendingSignal.aborted).toBe(true);
    expect(screen.queryByText('photo.png')).not.toBeInTheDocument();
    expect(screen.getByText('Awaiting image')).toBeInTheDocument();
  });
  it('gives a clear message when the service returns an HTML error page', async () => {
    vi.stubGlobal('fetch', vi.fn(async url => url.endsWith('health') ? response(health) : {
      ok: false, status: 502, json: async () => { throw new SyntaxError('Unexpected token <'); },
    }));
    render(<App />);
    await waitFor(() => expect(screen.queryByText('Connecting to local service…')).not.toBeInTheDocument());
    fireEvent.change(screen.getByLabelText('Choose an image'), { target: { files: [new File(['x'], 'image.png', { type: 'image/png' })] } });
    await userEvent.click(screen.getByRole('button', { name: /analyze image/i }));
    expect(await screen.findByRole('alert')).toHaveTextContent('The local service could not complete the analysis. Please try again.');
    expect(screen.queryByRole('meter')).not.toBeInTheDocument();
  });
});

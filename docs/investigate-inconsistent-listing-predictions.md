# Investigate inconsistent listing predictions

## Trace an area mismatch

Compare a listing with both carpet and built-up areas against the submitted sqft value.

Use the carpet figure for comparison. Mixing the two changes both model input and inferred unit price.

## Check configuration encoding

Select 1RK and then 1BHK for the same supported locality.

Inspect the labels and encoded values together. Log any unintended collapse into one configuration.

## Identify stale training artifacts

Compare the locality in a failed request against the region-specific training data and deployed model inputs.

If only newly added localities fail, compare training and deployment revisions before modifying the UI.

## Check impossible area values

Try zero and negative areas in a local validation test.

Require a clear validation failure without an infinite unit rate or a previous successful estimate.

## Trace display rounding

Pick an estimate near a lakh-to-crore display boundary and record its unformatted value.

Check that the displayed magnitude changes consistently with the unit label. Keep the original rupees in any report.

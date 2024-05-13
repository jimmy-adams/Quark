# Frequently Asked Questions (FAQ)

## Environment Issues

### Issue 1

Windows CPU mode does not support fp16.

**Solution**:

Because of torch [issue](https://github.com/pytorch/pytorch/issues/52291)， Windows CPU mode cannot perfectly support fp16.